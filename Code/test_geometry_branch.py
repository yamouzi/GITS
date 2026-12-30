import os
import sys
import time
import math
import argparse

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import torch
import torch.nn as nn
from torch_geometric.data import Data

from torch_points3d.models.instance_seg.geometry_branch import (
    LocalGeometryEncoder,
    GeometryConditionedModulation,
)


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def max_diff(a, b):
    return (a - b).abs().max().item()


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  [PASS] " + msg)


def make_cloud(n, seed=0, device=DEVICE, spread=8.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos = (torch.rand(n, 3, generator=g) - 0.5) * spread
    return pos.to(device)


def test_unit():
    print("\n========== A. 单元测试 (GeometryConditionedModulation) ==========")
    torch.manual_seed(0)
    C, K, H = 24, 16, 16
    N = 2048

    pos = make_cloud(N, seed=1)
    feats = torch.randn(N, C, device=DEVICE)
    batch = torch.zeros(N, dtype=torch.long, device=DEVICE)

    model = GeometryConditionedModulation(C, k=K, hidden_dim=H, zero_init=True).to(DEVICE)

    out = model(pos, feats, batch)
    check(out.shape == (N, C), "输出形状为 [N, C] = [{}, {}]".format(N, C))
    check(torch.isfinite(out).all().item(), "输出全部有限（无 NaN/Inf）")

    check(max_diff(out, feats) == 0.0, "zero_init=True 时初始输出严格等于输入（恒等映射）")

    model.zero_grad()
    feats_req = feats.clone().requires_grad_(True)
    out = model(pos, feats_req, batch)
    out.sum().backward()
    film_last = model.film[-1]
    check(film_last.weight.grad is not None and film_last.weight.grad.abs().sum().item() > 0,
          "第 1 步反传：FiLM 输出层权重有非零梯度")
    check(film_last.bias.grad is not None and film_last.bias.grad.abs().sum().item() > 0,
          "第 1 步反传：FiLM 输出层偏置有非零梯度")
    check(feats_req.grad is not None and torch.isfinite(feats_req.grad).all().item(),
          "第 1 步反传：输入特征梯度存在且有限")

    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.step()
    model.zero_grad()
    out2 = model(pos, feats, batch)
    out2.sum().backward()
    geo_encoder = model.geometry_encoder
    enc_grads = [p.grad for p in geo_encoder.parameters() if p.grad is not None]
    check(len(enc_grads) > 0 and any(g.abs().sum().item() > 0 for g in enc_grads),
          "优化一步后反传：几何编码器参数获得非零梯度（端到端可学习）")
    check(all(torch.isfinite(g).all().item() for g in enc_grads), "几何编码器梯度全部有限")

    model_eval = GeometryConditionedModulation(C, k=K, hidden_dim=H, zero_init=False).to(DEVICE)
    model_eval.eval()
    with torch.no_grad():
        base = model_eval(pos, feats, batch)
        check(torch.isfinite(base).all().item(), "zero_init=False 输出全部有限")

        shift = torch.tensor([13.7, -4.2, 8.1], device=DEVICE)
        out_shift = model_eval(pos + shift, feats, batch)
        d = max_diff(base, out_shift)
        check(d < 1e-3, "平移不变性：pos + 常数偏移，输出最大差={:.2e} < 1e-3".format(d))

        out_scale = model_eval(pos * 3.7, feats, batch)
        d = max_diff(base, out_scale)
        check(d < 1e-3, "尺度不变性：pos * 3.7，输出最大差={:.2e} < 1e-3".format(d))

    n0 = 700
    pos0 = make_cloud(n0, seed=2)
    pos1 = make_cloud(N - n0, seed=3)
    feat0 = torch.randn(n0, C, device=DEVICE)
    feat1 = torch.randn(N - n0, C, device=DEVICE)
    b0 = torch.zeros(n0, dtype=torch.long, device=DEVICE)
    b1 = torch.ones(N - n0, dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        joint = model_eval(torch.cat([pos0, pos1]), torch.cat([feat0, feat1]), torch.cat([b0, b1]))
        sep0 = model_eval(pos0, feat0, b0)
        sep1 = model_eval(pos1, feat1, b1)
    d0 = max_diff(joint[:n0], sep0)
    d1 = max_diff(joint[n0:], sep1)
    check(d0 < 1e-3 and d1 < 1e-3,
          "batch 隔离：联合前向与单独前向一致（max diff={:.2e}, {:.2e}）".format(d0, d1))

    perm = torch.randperm(N, device=DEVICE)
    with torch.no_grad():
        out_perm = model_eval(pos[perm], feats[perm], batch[perm])
        d = max_diff(out_perm, base[perm])
    check(d < 1e-3, "置换等变：打乱点顺序后输出一致（max diff={:.2e}）".format(d))

    with torch.no_grad():
        for name, p, f, b in [
            ("单点", torch.rand(1, 3, device=DEVICE), torch.randn(1, C, device=DEVICE),
             torch.zeros(1, dtype=torch.long, device=DEVICE)),
            ("两点", torch.rand(2, 3, device=DEVICE), torch.randn(2, C, device=DEVICE),
             torch.zeros(2, dtype=torch.long, device=DEVICE)),
            ("两个单点样本", torch.rand(2, 3, device=DEVICE), torch.randn(2, C, device=DEVICE),
             torch.tensor([0, 1], device=DEVICE)),
            ("重合点", torch.zeros(64, 3, device=DEVICE), torch.randn(64, C, device=DEVICE),
             torch.zeros(64, dtype=torch.long, device=DEVICE)),
            ("共线点", torch.stack([torch.arange(64, device=DEVICE).float(), torch.zeros(64, device=DEVICE), torch.zeros(64, device=DEVICE)], -1),
             torch.randn(64, C, device=DEVICE), torch.zeros(64, dtype=torch.long, device=DEVICE)),
        ]:
            o = model_eval(p, f, b)
            ok = o.shape == (p.shape[0], C) and torch.isfinite(o).all().item()
            check(ok, "退化输入[{}]：输出形状正确且有限".format(name))

    n_params = sum(p.numel() for p in GeometryConditionedModulation(C, k=K, hidden_dim=H).parameters())
    n_geo = sum(p.numel() for p in LocalGeometryEncoder(k=K, hidden_dim=H).parameters())
    print("  [INFO] 参数量: 单层模块={} (几何编码器={}, FiLM={})".format(
        n_params, n_geo, n_params - n_geo))

    n_perf = 20000
    pos_p = make_cloud(n_perf, seed=7)
    feat_p = torch.randn(n_perf, C, device=DEVICE)
    batch_p = torch.zeros(n_perf, dtype=torch.long, device=DEVICE)
    perf_model = GeometryConditionedModulation(C, k=K, hidden_dim=H, zero_init=False).to(DEVICE).eval()
    with torch.no_grad():
        for _ in range(2):
            perf_model(pos_p, feat_p, batch_p)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            perf_model(pos_p, feat_p, batch_p)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.time() - t0) / 5 * 1000.0
    print("  [INFO] 单层前向耗时 (N={}, C={}, k={}, {}): {:.1f} ms".format(
        n_perf, C, K, DEVICE, ms))


class FakeDataset:
    feature_dimension = 3
    num_classes = 3
    stuff_classes = [0]


def build_model(enable_branch):
    os.chdir(CODE_DIR)
    from hydra import compose, initialize
    from torch_points3d.models.model_factory import instantiate_model

    from omegaconf import OmegaConf
    with initialize(config_path="conf", job_name="test_gcm"):
        cfg = compose(config_name="config")
    OmegaConf.set_struct(cfg, False)
    cfg.models["Backbone-PAPER"].geometry_branch.enabled = bool(enable_branch)
    model = instantiate_model(cfg, FakeDataset())
    return model, cfg


def make_input_data(n_per_batch=1024, num_batches=2, grid=0.2, seed=0, device=DEVICE):
    g = torch.Generator(device="cpu").manual_seed(seed)
    xs, coords_all, batches = [], [], []
    for b in range(num_batches):
        cand = torch.randint(0, 60, (n_per_batch * 3, 3), generator=g)
        uniq = torch.unique(cand, dim=0)[:n_per_batch]
        n = uniq.shape[0]
        xs.append(uniq.float() * grid + grid * 0.5)
        coords_all.append(uniq.int())
        batches.append(torch.full((n,), b, dtype=torch.long))
    pos = torch.cat(xs).to(device)
    coords = torch.cat(coords_all).to(device)
    batch = torch.cat(batches).to(device)
    N = pos.shape[0]
    data = Data(
        pos=pos,
        coords=coords,
        batch=batch,
        x=torch.randn(N, FakeDataset.feature_dimension, device=device),
        y=torch.randint(0, 3, (N,), generator=g).to(device),
        instance_labels=torch.randint(0, 4, (N,), generator=g).to(device),
        geo_feats=torch.randn(N, 4, device=device),
    )
    return data


def test_integration():
    print("\n========== B. 集成测试 (完整 Backbone-PAPER 模型) ==========")
    device = DEVICE
    if device.type != "cuda":
        print("  [SKIP] 集成测试需要 GPU（MinkowskiEngine 稀疏卷积）")
        return

    print("\n-- B1. geometry_branch.enabled=False --")
    model_off, _ = build_model(False)
    check(model_off.geometry_branch is None,
          "关闭时 model.geometry_branch 为 None")
    check(not hasattr(model_off.Backbone, "geometry_stage_hooks"),
          "关闭时骨干上无 geometry_stage_hooks（零侵入）")
    model_off = model_off.to(device).eval()
    data = make_input_data()
    model_off.set_input(data, device)
    with torch.no_grad():
        model_off.forward(epoch=0)
    out_off = model_off.output
    check(torch.isfinite(out_off.semantic_logits).all().item(),
          "关闭分支：前向输出有限，semantic_logits {}".format(tuple(out_off.semantic_logits.shape)))
    del model_off
    torch.cuda.empty_cache()

    print("\n-- B2. geometry_branch.enabled=True --")
    model_on, _ = build_model(True)
    check(model_on.geometry_branch is not None,
          "开启时 model.geometry_branch 非空")
    hooks = getattr(model_on.Backbone, "geometry_stage_hooks", None)
    check(hooks is not None and len(hooks) == 3,
          "decoder 上挂载 3 个几何调制 hook（stages=[-1,-2,-3]），实际 keys={}".format(
              list(hooks.keys()) if hooks is not None else None))
    for i in range(len(model_on.Backbone.up_modules)):
        if str(i) in hooks:
            expected_ch = int(model_on.opt["backbone"]["config"]["up_conv"]["up_conv_nn"][i][1])
            check(hooks[str(i)].channels == expected_ch,
                  "stage {} 通道匹配: {} == up_conv_nn[{}][1]".format(i, expected_ch, i))

    gcm_params = []
    for k in hooks.keys():
        gcm_params += list(hooks[k].parameters())
    n_gcm = sum(p.numel() for p in gcm_params)
    n_all = sum(p.numel() for p in model_on.parameters())
    print("  [INFO] GCM 分支参数量={}，占全部参数 {:.3f}%".format(n_gcm, 100.0 * n_gcm / n_all))
    check(n_gcm > 0, "GCM 分支参数已注册在模型中")

    model_on = model_on.to(device).train()
    model_on.set_input(data, device)
    t0 = time.time()
    model_on.forward(epoch=0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print("  [INFO] 完整模型前向耗时: {:.2f} s".format(time.time() - t0))
    out_on = model_on.output
    for name in ("semantic_logits", "offset_logits", "embed_logits"):
        t = getattr(out_on, name)
        check(torch.isfinite(t).all().item(), "前向输出 {} 有限，shape={}".format(name, tuple(t.shape)))

    loss = (out_on.semantic_logits.mean() + out_on.offset_logits.mean() + out_on.embed_logits.mean())
    loss.backward()
    step1_grads = 0
    for k in hooks.keys():
        g = hooks[k].film[-1].weight.grad
        if g is not None and g.abs().sum().item() > 0:
            step1_grads += 1
    check(step1_grads == len(hooks),
          "第 1 步反传：{} / {} 个 hook 的 FiLM 输出层梯度非零".format(step1_grads, len(hooks)))
    opt = torch.optim.SGD(model_on.parameters(), lr=0.01)
    opt.step()
    model_on.zero_grad()

    model_on.set_input(data, device)
    model_on.forward(epoch=0)
    out_on2 = model_on.output
    loss2 = (out_on2.semantic_logits.mean() + out_on2.offset_logits.mean() + out_on2.embed_logits.mean())
    loss2.backward()
    enc_grad_ok = 0
    for k in hooks.keys():
        gs = [p.grad for p in hooks[k].geometry_encoder.parameters() if p.grad is not None]
        if len(gs) > 0 and any(g.abs().sum().item() > 0 for g in gs):
            enc_grad_ok += 1
    check(enc_grad_ok == len(hooks),
          "优化一步后反传：{} / {} 个 hook 的几何编码器梯度非零".format(enc_grad_ok, len(hooks)))

    print("\n-- B3. 零初始化恒等 & 非零调制生效 --")
    model_on.zero_grad()
    model_on.eval()
    model_on.set_input(data, device)
    with torch.no_grad():
        model_on.forward(epoch=0)
        sem_before = model_on.output.semantic_logits.clone()
    with torch.no_grad():
        for k in hooks.keys():
            nn.init.normal_(hooks[k].film[-1].weight, std=0.05)
            nn.init.normal_(hooks[k].film[-1].bias, std=0.05)
    model_on.set_input(data, device)
    with torch.no_grad():
        model_on.forward(epoch=0)
        sem_after = model_on.output.semantic_logits.clone()
    diff = max_diff(sem_before, sem_after)
    check(torch.isfinite(sem_after).all().item(), "非零调制后输出有限")
    check(diff > 1e-6, "FiLM 权重非零时输出确实被改变（max diff={:.2e}）".format(diff))

    print("\n  [INFO] 集成测试全部通过")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", action="store_true", help="只跑单元测试")
    parser.add_argument("--integration", action="store_true", help="只跑集成测试")
    args = parser.parse_args()

    print("Device:", DEVICE, "| torch:", torch.__version__)
    if not args.unit and not args.integration:
        args.unit = args.integration = True
    if args.unit:
        test_unit()
    if args.integration:
        test_integration()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
