import time
import heapq
import torch
import torch.nn as nn
import numpy as np
from .sparsegpt import SparseGPT
from .layerwrapper import WrappedGPT
from .data import get_loaders

from .ablate import AblateGPT


def safe_to_device(tensor, device):
    """安全地将张量移动到设备，处理None情况"""
    return tensor.to(device) if tensor is not None else None


def find_layers(module, layers=[nn.Linear], name=''):
    """
    Recursively find the layers of a certain type in a module.
    """
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res


def check_sparsity(model):
    use_cache = model.config.use_cache
    model.config.use_cache = False
    if "OPT" in model.__class__.__name__:
        layers = model.model.decoder.layers
    else:
        layers = model.model.layers
    count = 0
    total_params = 0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        sub_count = 0
        sub_params = 0
        for name in subset:
            W = subset[name].weight.data
            count += (W == 0).sum().item()
            total_params += W.numel()
            sub_count += (W == 0).sum().item()
            sub_params += W.numel()
        print(f"layer {i} sparsity {float(sub_count) / sub_params:.6f}")
    model.config.use_cache = use_cache
    return float(count) / total_params


def prepare_calibration_input(model, dataloader, device, nsamples=128):
    use_cache = model.config.use_cache
    model.config.use_cache = False

    if "OPT" in model.__class__.__name__:
        layers = model.model.decoder.layers
    else:
        layers = model.model.layers

    if hasattr(model, 'hf_device_map') and "model.embed_tokens" in model.hf_device_map:
        device = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=device)
    inps.requires_grad = False
    cache = {'i': 0, 'attention_mask': None, "position_ids": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs.get('attention_mask', None)
            if "OPT" not in model.__class__.__name__:
                cache['position_ids'] = kwargs.get('position_ids', None)
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(device))
        except ValueError:
            pass
    layers[0] = layers[0].module

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']
    model.config.use_cache = use_cache

    return inps, outs, attention_mask, position_ids


def return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before):
    thres_cumsum = sum_before * alpha
    sort_mask = tmp_metric <= thres_cumsum.reshape((-1, 1))
    thres = torch.gather(sort_res[0], dim=1, index=sort_mask.sum(dim=1, keepdims=True) - 1)
    W_mask = (W_metric <= thres)
    cur_sparsity = (W_mask == True).sum() / W_mask.numel()
    return W_mask, cur_sparsity


# ==================== RIA 剪枝方法 ====================

def prune_ria(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    """
    RIA (Relative Importance and Activations) 剪枝方法

    核心公式: W_metric = (|W|/sum(|W|, dim=0) + |W|/sum(|W|, dim=1)) * (sqrt(scaler_row))^a

    参数:
        args: 包含以下属性
            - sparsity_ratio: 目标稀疏度
            - nsamples: 校准样本数量
            - seed: 随机种子
            - a: 激活指数 (默认0.5)
            - per_outneuron: 是否按输出神经元剪枝
            - use_variant: 是否使用wanda变体
        model: 要剪枝的模型
        tokenizer: 分词器
        device: 计算设备
        prune_n, prune_m: N:M结构化稀疏参数
    """
    use_cache = model.config.use_cache
    model.config.use_cache = False

    # 获取激活指数，默认为0.5
    activation_exp = getattr(args, 'a', 0.5)
    per_outneuron = getattr(args, 'per_outneuron', False)

    print(f"RIA剪枝开始 - 激活指数a={activation_exp}, per_outneuron={per_outneuron}")

    # 加载校准数据
    print("loading calibration data")
    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed,
                                seqlen=model.seqlen, tokenizer=tokenizer)
    print("dataset loading complete")

    # 准备校准输入
    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(
            model, dataloader, device, nsamples=args.nsamples)

    # 获取模型层
    if "OPT" in model.__class__.__name__:
        layers = model.model.decoder.layers
    else:
        layers = model.model.layers

    # 逐层处理
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        # 处理多GPU情况
        if hasattr(model, 'hf_device_map') and f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        # 包装层以收集激活统计
        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        # 注册前向钩子
        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        # 前向传播收集激活
        for j in range(args.nsamples):
            with torch.no_grad():
                if "OPT" in model.__class__.__name__:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                else:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask,
                                    position_ids=position_ids)[0]

        # 移除钩子
        for h in handles:
            h.remove()

        # 对每个子层进行剪枝
        for name in subset:
            print(f"pruning layer {i} name {name}")
            W = subset[name].weight.data.clone()

            # ========== RIA核心度量计算 ==========
            # 相对重要性：行方向 + 列方向的归一化
            W_abs = torch.abs(W)
            # 列方向归一化: |W| / sum(|W|, dim=0)
            col_norm = W_abs / (torch.sum(W_abs, dim=0) + 1e-10)
            # 行方向归一化: |W| / sum(|W|, dim=1)
            row_norm = W_abs / (torch.sum(W_abs, dim=1, keepdim=True) + 1e-10)
            # 相对重要性
            relative_importance = col_norm + row_norm

            # 激活感知: sqrt(scaler_row)^a
            activation_scale = torch.sqrt(wrapped_layers[name].scaler_row.reshape((1, -1)))
            activation_scale = torch.pow(activation_scale, activation_exp)

            # 最终RIA度量
            W_metric = relative_importance * activation_scale
            # =====================================

            # 初始化掩码
            W_mask = (torch.zeros_like(W_metric) == 1)

            if prune_n != 0:
                # N:M结构化稀疏
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii:(ii + prune_m)].float()
                        W_mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
            else:
                # 非结构化稀疏
                if per_outneuron:
                    # 按输出神经元剪枝 (Wanda的策略)
                    sort_res = torch.sort(W_metric, dim=-1, stable=True)
                    indices = sort_res[1][:, :int(W_metric.shape[1] * args.sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)
                else:
                    if getattr(args, 'use_variant', False):
                        # Wanda变体
                        sort_res = torch.sort(W_metric, dim=-1, stable=True)
                        tmp_metric = torch.cumsum(sort_res[0], dim=1)
                        sum_before = W_metric.sum(dim=1)

                        alpha = 0.4
                        alpha_hist = [0., 0.8]
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                        while (torch.abs(cur_sparsity - args.sparsity_ratio) > 0.001) and \
                                (alpha_hist[1] - alpha_hist[0] >= 0.001):
                            if cur_sparsity > args.sparsity_ratio:
                                alpha_new = (alpha + alpha_hist[0]) / 2.0
                                alpha_hist[1] = alpha
                            else:
                                alpha_new = (alpha + alpha_hist[1]) / 2.0
                                alpha_hist[0] = alpha
                            alpha = alpha_new
                            W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                        print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")
                    else:
                        # 全局阈值剪枝
                        thresh = torch.sort(W_metric.flatten().cuda())[0][
                            int(W.shape[0] * W.shape[1] * args.sparsity_ratio)].cpu()
                        W_mask = (W_metric <= thresh)

            # 应用掩码
            subset[name].weight.data[W_mask] = 0

        # 更新到下一层
        for j in range(args.nsamples):
            with torch.no_grad():
                if "OPT" in model.__class__.__name__:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                else:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask,
                                    position_ids=position_ids)[0]
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()
    print("RIA剪枝完成!")


def prune_ria_owl(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    """
    RIA + OWL: 结合RIA度量和OWL的层级稀疏度分配

    第一阶段: 使用RIA度量计算每层的异常值比例
    第二阶段: 使用OWL算法调整每层的稀疏度
    第三阶段: 使用调整后的稀疏度进行RIA剪枝
    """
    use_cache = model.config.use_cache
    model.config.use_cache = False

    activation_exp = getattr(args, 'a', 0.5)
    Hyper_m = getattr(args, 'Hyper_m', 5)
    Lamda = getattr(args, 'Lamda', 0.08)

    print("=" * 50)
    print(f"RIA-OWL剪枝开始")
    print(f"激活指数a={activation_exp}, Hyper_m={Hyper_m}, Lambda={Lamda}")
    print("=" * 50)

    # ========== 第一阶段：计算每层的异常值比例 ==========
    print("\n第一阶段：计算LOD（层级异常值分布）...")

    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed,
                                seqlen=model.seqlen, tokenizer=tokenizer)

    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(
            model, dataloader, device, nsamples=args.nsamples)

    if "OPT" in model.__class__.__name__:
        layers = model.model.decoder.layers
    else:
        layers = model.model.layers

    all_layer_ratio = []

    # 第一次遍历：计算异常值
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        if hasattr(model, 'hf_device_map') and f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            with torch.no_grad():
                if "OPT" in model.__class__.__name__:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                else:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask,
                                    position_ids=position_ids)[0]

        for h in handles:
            h.remove()

        # 收集当层的RIA metric
        layer_wmetric = []
        for name in subset:
            W = subset[name].weight.data
            W_abs = torch.abs(W)
            col_norm = W_abs / (torch.sum(W_abs, dim=0) + 1e-10)
            row_norm = W_abs / (torch.sum(W_abs, dim=1, keepdim=True) + 1e-10)
            relative_importance = col_norm + row_norm
            activation_scale = torch.pow(torch.sqrt(wrapped_layers[name].scaler_row.reshape((1, -1))), activation_exp)
            W_metric = relative_importance * activation_scale
            layer_wmetric.append(W_metric.cpu())

        # 前向传播到下一层
        for j in range(args.nsamples):
            with torch.no_grad():
                if "OPT" in model.__class__.__name__:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                else:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask,
                                    position_ids=position_ids)[0]
        inps, outs = outs, inps

        # 合并当前层的所有W_metric
        layer_wmetric = torch.cat([torch.flatten(x) for x in layer_wmetric])

        # 计算异常值比例
        mean_val = torch.mean(layer_wmetric)
        threshold = mean_val * Hyper_m
        outlier_ratio = (layer_wmetric > threshold).sum().item() / layer_wmetric.numel() * 100

        print(f"层 {i} 异常值比例: {outlier_ratio:.2f}%")
        all_layer_ratio.append(outlier_ratio)

    # ========== 第二阶段：调整稀疏率 ==========
    print("\n调整前的异常值比例:", [f"{x:.2f}" for x in all_layer_ratio])

    all_layer_ratio = np.array(all_layer_ratio)

    # OWL的归一化和调整
    if all_layer_ratio.max() > all_layer_ratio.min():
        all_layer_ratio = ((all_layer_ratio - all_layer_ratio.min()) *
                           (1 / (all_layer_ratio.max() - all_layer_ratio.min()) * Lamda * 2))
    else:
        all_layer_ratio = np.ones_like(all_layer_ratio) * Lamda

    all_layer_ratio = all_layer_ratio - np.mean(all_layer_ratio) + (1 - args.sparsity_ratio)
    all_layer_ratio = np.clip(all_layer_ratio, 0.01, 0.99)

    print(f"调整后 - 均值: {np.mean(all_layer_ratio):.3f}, "
          f"最大: {np.max(all_layer_ratio):.3f}, 最小: {np.min(all_layer_ratio):.3f}")
    print("调整后的密度比例:", [f"{x:.3f}" for x in all_layer_ratio])

    # ========== 第三阶段：使用调整后的稀疏率进行RIA剪枝 ==========
    print("\n第三阶段：开始RIA剪枝...")
    print("=" * 50)

    # 重新初始化
    model.config.use_cache = False
    torch.cuda.empty_cache()

    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed,
                                seqlen=model.seqlen, tokenizer=tokenizer)

    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(
            model, dataloader, device, nsamples=args.nsamples)

    if "OPT" in model.__class__.__name__:
        layers = model.model.decoder.layers
    else:
        layers = model.model.layers

    per_outneuron = getattr(args, 'per_outneuron', False)

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        # 获取当前层的稀疏率
        layer_sparsity_ratio = 1 - all_layer_ratio[i]
        layer_sparsity_ratio = np.clip(layer_sparsity_ratio, 0.0, 0.99)

        print(f"\n层 {i}: 密度={all_layer_ratio[i]:.3f}, 稀疏率={layer_sparsity_ratio:.3f}")

        if hasattr(model, 'hf_device_map') and f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            with torch.no_grad():
                if "OPT" in model.__class__.__name__:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                else:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask,
                                    position_ids=position_ids)[0]

        for h in handles:
            h.remove()

        # 对每个子模块进行剪枝
        for name in subset:
            print(f"  修剪 {name}")
            W = subset[name].weight.data.clone()

            # RIA度量计算
            W_abs = torch.abs(W)
            col_norm = W_abs / (torch.sum(W_abs, dim=0) + 1e-10)
            row_norm = W_abs / (torch.sum(W_abs, dim=1, keepdim=True) + 1e-10)
            relative_importance = col_norm + row_norm
            activation_scale = torch.pow(torch.sqrt(wrapped_layers[name].scaler_row.reshape((1, -1))), activation_exp)
            W_metric = relative_importance * activation_scale

            W_mask = (torch.zeros_like(W_metric) == 1)

            if prune_n != 0:
                # N:M结构化稀疏
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii:(ii + prune_m)].float()
                        W_mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
            else:
                # 非结构化稀疏 - 使用OWL计算的层级稀疏度
                if layer_sparsity_ratio > 0:
                    if per_outneuron:
                        sort_res = torch.sort(W_metric, dim=-1, stable=True)
                        indices = sort_res[1][:, :int(W_metric.shape[1] * layer_sparsity_ratio)]
                        W_mask.scatter_(1, indices, True)
                    else:
                        thresh = torch.sort(W_metric.flatten().cuda())[0][
                            int(W.numel() * layer_sparsity_ratio)].cpu()
                        W_mask = (W_metric <= thresh)

            subset[name].weight.data[W_mask] = 0

            actual_sparsity = W_mask.sum().item() / W_mask.numel()
            print(f"    实际稀疏率: {actual_sparsity:.3f}")

        # 更新到下一层
        for j in range(args.nsamples):
            with torch.no_grad():
                if "OPT" in model.__class__.__name__:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                else:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask,
                                    position_ids=position_ids)[0]
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("RIA-OWL剪枝完成!")
    print("=" * 50)


# ==================== 原有的剪枝方法 ====================

def prune_magnitude(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    layers = model.model.layers
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        for name in subset:
            W = subset[name].weight.data
            W_metric = torch.abs(W)
            if prune_n != 0:
                W_mask = (torch.zeros_like(W) == 1)
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii:(ii + prune_m)].float()
                        W_mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
            else:
                thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel() * args.sparsity_ratio)].cpu()
                W_mask = (W_metric <= thresh)
            W[W_mask] = 0


def prune_wanda(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    use_cache = model.config.use_cache
    model.config.use_cache = False

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed, seqlen=model.seqlen, tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(model, dataloader, device,
                                                                             nsamples=args.nsamples)

    layers = model.model.layers
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        for h in handles:
            h.remove()

        for name in subset:
            print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(
                wrapped_layers[name].scaler_row.reshape((1, -1)))

            W_mask = (torch.zeros_like(W_metric) == 1)
            if prune_n != 0:
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii:(ii + prune_m)].float()
                        W_mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
            else:
                sort_res = torch.sort(W_metric, dim=-1, stable=True)
                if args.use_variant:
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    sum_before = W_metric.sum(dim=1)
                    alpha = 0.4
                    alpha_hist = [0., 0.8]
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    while (torch.abs(cur_sparsity - args.sparsity_ratio) > 0.001) and (
                            alpha_hist[1] - alpha_hist[0] >= 0.001):
                        if cur_sparsity > args.sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha
                        alpha = alpha_new
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")
                else:
                    indices = sort_res[1][:, :int(W_metric.shape[1] * args.sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)

            subset[name].weight.data[W_mask] = 0

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()


@torch.no_grad()
def prune_sparsegpt(args, model, tokenizer, dev, prune_n=0, prune_m=0):
    print('Starting ...')
    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed, seqlen=model.seqlen, tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    if "model.embed_tokens" in model.hf_device_map:
        dev = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev)
    cache = {'i': 0, 'attention_mask': None, "position_ids": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['position_ids'] = kwargs['position_ids']
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i]
        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            print(f"layer {i} device {dev}")
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        subset = find_layers(layer)
        gpts = {}
        for name in subset:
            gpts[name] = SparseGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            print('Pruning ...')
            gpts[name].fasterprune(args.sparsity_ratio, prune_n=prune_n, prune_m=prune_m, percdamp=0.01, blocksize=128)
            gpts[name].free()

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        layers[i] = layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()


@torch.no_grad()
def prune_ablate(args, model, tokenizer, dev, prune_n=0, prune_m=0):
    print('Starting ...')
    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed, seqlen=model.seqlen, tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False

    if "OPT" in model.__class__.__name__:
        layers = model.model.decoder.layers
    else:
        layers = model.model.layers

    if "model.embed_tokens" in model.hf_device_map:
        dev = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev)
    cache = {'i': 0, 'attention_mask': None, "position_ids": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            if "OPT" in model.__class__.__name__:
                cache['position_ids'] = None
            else:
                cache['position_ids'] = kwargs['position_ids']
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i]
        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            print(f"layer {i} device {dev}")
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        subset = find_layers(layer)
        gpts = {}
        for name in subset:
            gpts[name] = AblateGPT(subset[name], gradient_path=args.gradient_path)

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            if "OPT" in model.__class__.__name__:
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
            else:
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            print('Pruning ...')
            if args.prune_method == "ablate_wanda_seq":
                prune_mask = gpts[name].get_wanda_mask(args.sparsity_ratio, prune_n, prune_m)
            elif args.prune_method == "ablate_mag_seq":
                prune_mask = gpts[name].get_mag_mask(args.sparsity_ratio, prune_n, prune_m)
            elif args.prune_method == "ablate_prunerzero_seq":
                indexed_name = f'{name}_layer_{i}'
                prune_mask = gpts[name].get_prunerzero_mask(args.sparsity_ratio, prune_n, prune_m, indexed_name)
            elif "iter" in args.prune_method:
                prune_mask = None

            indexed_name = f'{name}_layer_{i}'
            gpts[name].fasterprune(args, args.sparsity_ratio, mask=prune_mask, prune_n=prune_n, prune_m=prune_m,
                                   percdamp=0.01, blocksize=128, indexed_name=indexed_name)
            gpts[name].free()

        for j in range(args.nsamples):
            if "OPT" in model.__class__.__name__:
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
            else:
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        layers[i] = layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()


def prune_pruner_zero(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0, engine=None):
    use_cache = model.config.use_cache
    model.config.use_cache = False

    if args.gradient_path is None:
        raise ValueError("gradient_path参数未指定，请提供有效路径")

    try:
        with open(args.gradient_path, 'rb') as file:
            gradients = torch.load(file, map_location=torch.device('cpu'))
    except Exception as e:
        raise RuntimeError(f"加载梯度文件时发生错误: {e}")

    print("加载校准数据")
    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed, seqlen=model.seqlen, tokenizer=tokenizer)
    print("数据集加载完成")

    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(model, dataloader, device,
                                                                             nsamples=args.nsamples)

    layers = model.model.layers
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        for h in handles:
            h.remove()

        for name in subset:
            indexed_name = f'{name}_layer_{i}'
            print(f"正在修剪第{i}层，名称: {name}")
            W = torch.abs(subset[name].weight.data)
            X = wrapped_layers[name].scaler_row.reshape((1, -1))
            G = gradients.get(indexed_name, None)

            if G is None:
                raise ValueError(f"没有找到梯度信息: {indexed_name}")

            W_metric = engine.forward(
                W.to(dtype=torch.float32),
                G.to(device=W.device, dtype=torch.float32),
                X.to(device=W.device, dtype=torch.float32),
            )
            assert W_metric is not None

            W_mask = (torch.zeros_like(W_metric) == 1)
            if prune_n != 0:
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii:(ii + prune_m)].float()
                        W_mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
            else:
                sort_res = torch.sort(W_metric, dim=-1, stable=True)
                if args.use_variant:
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    sum_before = W_metric.sum(dim=1)
                    alpha = 0.4
                    alpha_hist = [0., 0.8]
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    while (torch.abs(cur_sparsity - args.sparsity_ratio) > 0.001) and (
                            alpha_hist[1] - alpha_hist[0] >= 0.001):
                        if cur_sparsity > args.sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha
                        alpha = alpha_new
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    print(f"找到的alpha: {alpha} 稀疏度: {cur_sparsity:.6f}")
                else:
                    indices = sort_res[1][:, :int(W_metric.shape[1] * args.sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)

            subset[name].weight.data[W_mask] = 0

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()


def prune_TSP(args, model, tokenizer, device=torch.device("cuda:0"),
                          prune_n=0, prune_m=0, engine=None):
    """OWL with correct outlier calculation (using Wanda metric)"""
    use_cache = model.config.use_cache
    model.config.use_cache = False

    print("=" * 50)
    print("OWL剪枝开始（使用正确的离群值计算）")
    print("=" * 50)

    print("第一阶段：计算LOD（层级异常值分布）...")

    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed,
                                seqlen=model.seqlen, tokenizer=tokenizer)

    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(
            model, dataloader, device, nsamples=args.nsamples)

    layers = model.model.layers
    all_layer_ratio = []

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        for h in handles:
            h.remove()

        layer_wmetric = []
        for name in subset:
            W = torch.abs(subset[name].weight.data)
            X = torch.sqrt(wrapped_layers[name].scaler_row.reshape((1, -1)))
            outlier_score = W * X
            layer_wmetric.append(outlier_score.cpu())

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        inps, outs = outs, inps

        layer_wmetric = torch.cat([torch.flatten(x) for x in layer_wmetric])
        Hyper_m = getattr(args, 'Hyper_m', 5)
        mean_val = torch.mean(layer_wmetric)
        threshold = mean_val * Hyper_m
        outlier_ratio = ((layer_wmetric > threshold).sum().item() / layer_wmetric.numel() * 100)

        print(f"层 {i} 异常值比例: {outlier_ratio:.2f}%")
        all_layer_ratio.append(outlier_ratio)

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()

    print("\n调整前的异常值比例:", all_layer_ratio)

    all_layer_ratio = np.array(all_layer_ratio)
    Lamda = getattr(args, 'Lamda', 0.08)

    print(f"Hyper_m: {Hyper_m}, Lambda: {Lamda}")

    if all_layer_ratio.max() > all_layer_ratio.min():
        all_layer_ratio = ((all_layer_ratio - all_layer_ratio.min()) *
                           (1 / (all_layer_ratio.max() - all_layer_ratio.min()) * Lamda * 2))
    else:
        all_layer_ratio = np.ones_like(all_layer_ratio) * Lamda

    all_layer_ratio = all_layer_ratio - np.mean(all_layer_ratio) + (1 - args.sparsity_ratio)
    all_layer_ratio = np.clip(all_layer_ratio, 0.01, 0.99)

    print(f"调整后 - 均值: {np.mean(all_layer_ratio):.3f}, "
          f"最大: {np.max(all_layer_ratio):.3f}, 最小: {np.min(all_layer_ratio):.3f}")
    print("调整后的密度比例:", [f"{x:.3f}" for x in all_layer_ratio])

    print("\n第三阶段：开始剪枝...")
    print("=" * 50)

    model.config.use_cache = False
    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed,
                                seqlen=model.seqlen, tokenizer=tokenizer)

    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(
            model, dataloader, device, nsamples=args.nsamples)

    layers = model.model.layers

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        layer_sparsity_ratio = 1 - all_layer_ratio[i]
        layer_sparsity_ratio = np.clip(layer_sparsity_ratio, 0.0, 0.99)

        print(f"\n层 {i}: 密度={all_layer_ratio[i]:.3f}, 稀疏率={layer_sparsity_ratio:.3f}")

        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps = inps.to(dev)
            outs = outs.to(dev)
            attention_mask = safe_to_device(attention_mask, dev)
            position_ids = safe_to_device(position_ids, dev)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        for h in handles:
            h.remove()

        for name in subset:
            indexed_name = f'{name}_layer_{i}'
            print(f"  正在修剪 {name}")

            W = torch.abs(subset[name].weight.data)
            X = torch.sqrt(wrapped_layers[name].scaler_row.reshape((1, -1)))

            if engine is not None and args.gradient_path is not None:
                G = gradients.get(indexed_name, None) if 'gradients' in locals() else None
                if G is None:
                    try:
                        with open(args.gradient_path, 'rb') as file:
                            gradients = torch.load(file, map_location=torch.device('cpu'))
                        G = gradients.get(indexed_name, torch.ones_like(W))
                    except:
                        G = torch.ones_like(W)

                W_metric = engine.forward(
                    W.to(dtype=torch.float32),
                    G.to(device=W.device, dtype=torch.float32),
                    X.to(device=W.device, dtype=torch.float32),
                )
            else:
                W_metric = W * X

            W_mask = (torch.zeros_like(W_metric) == 1)

            if prune_n != 0:
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii:(ii + prune_m)].float()
                        W_mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
            else:
                if layer_sparsity_ratio > 0:
                    if args.use_variant:
                        sort_res = torch.sort(W_metric, dim=-1, stable=True)
                        tmp_metric = torch.cumsum(sort_res[0], dim=1)
                        sum_before = W_metric.sum(dim=1)

                        alpha = 0.4
                        alpha_hist = [0., 0.8]
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)

                        while (torch.abs(cur_sparsity - layer_sparsity_ratio) > 0.001) and \
                                (alpha_hist[1] - alpha_hist[0] >= 0.001):
                            if cur_sparsity > layer_sparsity_ratio:
                                alpha_new = (alpha + alpha_hist[0]) / 2.0
                                alpha_hist[1] = alpha
                            else:
                                alpha_new = (alpha + alpha_hist[1]) / 2.0
                                alpha_hist[0] = alpha
                            alpha = alpha_new
                            W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    else:
                        sort_res = torch.sort(W_metric, dim=-1, stable=True)
                        indices = sort_res[1][:, :int(W_metric.shape[1] * layer_sparsity_ratio)]
                        W_mask.scatter_(1, indices, True)

            subset[name].weight.data[W_mask] = 0
            actual_sparsity = W_mask.sum().item() / W_mask.numel()
            print(f"    实际稀疏率: {actual_sparsity:.3f}")

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("OWL剪枝完成！")
    print("=" * 50)