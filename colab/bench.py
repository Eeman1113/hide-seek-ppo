import time, torch
from hideseek.model import ActorCritic
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
x = torch.randn(8192, 8, 15, 15, device="cuda")
for name, amp, cl in [("fp32/tf32", False, False), ("bf16", True, False), ("bf16+channels_last", True, True)]:
    net = ActorCritic(15).cuda()
    xx = x
    if cl:
        net = net.to(memory_format=torch.channels_last); xx = x.contiguous(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters())
    for i in range(25):
        if i == 5: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            l, v = net(xx)
        loss = l.float().logsumexp(-1).mean() + v.float().pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); print(f"{name:22s} {(time.time() - t) / 20 * 1000:.1f} ms / minibatch", flush=True)
