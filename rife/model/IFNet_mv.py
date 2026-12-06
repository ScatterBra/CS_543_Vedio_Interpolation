"""RIFE (IFNet) with motion vectors and depth as extra inputs: method (4) of the project.

The engine gives, for every pixel of the middle frame, an offset to its I0 sample (the two-segment concat v3 field:
I2 -> I0 motion vectors splatted to the middle frame, holes filled from the background). Under linear motion the
flow towards I2 is minus that. RIFE's first block (block0) still estimates its own coarse flow; a small gate network
then decides per pixel how much of it to replace by the motion-vector flow:

    flow = flow_rife + g * (flow_mv - flow_rife),   g in [0, 1], one gate for the I0 side and one for the I2 side

g = sigmoid(logits) and the gate's last layer starts at weight 0, bias -8 (g = 3.4e-4), so the network starts
practically as the pretrained RIFE (checked: within 0.004 dB of the stored RIFE predictions, per group).
block1 and block2 then refine the gated flow as they refine RIFE's own flow; the teacher and the distillation are
unchanged. Inputs of the gate: I0, I2, both of them warped by each flow and how much the two warps disagree, the two
flows, whether an I2 pixel landed on this pixel when splatting, and the inverse depths of the I2 and I0 surfaces.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .IFNet import IFNet, conv
from .warplayer import warp

FLOW_SCALE = 32.0  # flows enter the gate divided by this (pixels)
# Initial gate logit: g = sigmoid(-8) = 3.4e-4, so the coarse flow moves at most ~0.05 px towards the motion vectors and
# the network starts practically as the pretrained RIFE. (A zero-initialised clamp(h, 0, 1) gate was tried first: a plain
# clamp stops the gradient once h < 0, and a straight-through clamp let h grow without bound, which blew up the
# gradients of the gate and of block0 within 200 steps.)
GATE_BIAS = -8.0
EXTRA_CHANNELS = 5  # landed, crack-closed, inverse depth of I2 (x10), inverse depth of I0 (x10), their relative difference


class MVGate(nn.Module):
    def __init__(self, cin, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(conv(cin, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))  # to 1/4 resolution
        self.convblock = nn.Sequential(conv(c, c), conv(c, c), conv(c, c), conv(c, c))
        self.head = nn.Conv2d(c, 2, 3, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, GATE_BIAS)

    def forward(self, x):
        """Returns the gate logits at full resolution; g = sigmoid(logits)."""
        h = self.conv0(x)
        h = self.convblock(h) + h
        return F.interpolate(self.head(h), size=x.shape[-2:], mode='bilinear', align_corners=False)


def gate_inputs(img0, img1, flow_rife, flow_mv, extra):
    flow_rife = flow_rife.detach()  # the gate reads block0's flow but sends no gradient back into block0 through it
    w0m, w1m = warp(img0, flow_mv[:, :2]), warp(img1, flow_mv[:, 2:4])
    w0r, w1r = warp(img0, flow_rife[:, :2]), warp(img1, flow_rife[:, 2:4])
    return torch.cat([img0, img1, w0m, w1m, (w0m - w1m).abs().amax(1, keepdim=True),
                      w0r, w1r, (w0r - w1r).abs().amax(1, keepdim=True),
                      flow_mv / FLOW_SCALE, flow_rife / FLOW_SCALE, extra], 1)


class IFNetMV(IFNet):
    def __init__(self):
        super().__init__()
        self.gate = MVGate(6 + 6 + 1 + 6 + 1 + 4 + 4 + EXTRA_CHANNELS)

    def forward(self, x, flow_mv=None, extra=None, scale=[4, 2, 1], timestep=0.5):
        """x: I0, I2 (and the ground truth when training, for the teacher), [0, 1], BGR like the original RIFE.
        flow_mv: (B, 4, H, W) middle -> I0 and middle -> I2 in pixels; None runs the plain RIFE (gate off).
        extra: (B, EXTRA_CHANNELS, H, W). Returns RIFE's outputs plus the gate g (None when it is off)."""
        img0 = x[:, :3]
        img1 = x[:, 3:6]
        gt = x[:, 6:]  # empty at inference
        flow_list = []
        merged = []
        mask_list = []
        warped_img0 = img0
        warped_img1 = img1
        flow = None
        g = None
        loss_distill = 0
        stu = [self.block0, self.block1, self.block2]
        for i in range(3):
            if flow is not None:
                flow_d, mask_d = stu[i](torch.cat((img0, img1, warped_img0, warped_img1, mask), 1), flow, scale=scale[i])
                flow = flow + flow_d
                mask = mask + mask_d
            else:
                flow, mask = stu[i](torch.cat((img0, img1), 1), None, scale=scale[i])
                self.flow_rife = flow  # RIFE's own coarse flow, kept for the optional gate supervision in train_mv.py
                if flow_mv is not None:  # the only change to IFNet.forward
                    self.gate_logits = self.gate(gate_inputs(img0, img1, flow, flow_mv, extra))
                    g = torch.sigmoid(self.gate_logits)
                    gg = torch.cat([g[:, :1], g[:, :1], g[:, 1:2], g[:, 1:2]], 1)
                    flow = flow + gg * (flow_mv - flow)
            mask_list.append(torch.sigmoid(mask))
            flow_list.append(flow)
            warped_img0 = warp(img0, flow[:, :2])
            warped_img1 = warp(img1, flow[:, 2:4])
            merged.append((warped_img0, warped_img1))
        if gt.shape[1] == 3:
            flow_d, mask_d = self.block_tea(torch.cat((img0, img1, warped_img0, warped_img1, mask, gt), 1), flow, scale=1)
            flow_teacher = flow + flow_d
            warped_img0_teacher = warp(img0, flow_teacher[:, :2])
            warped_img1_teacher = warp(img1, flow_teacher[:, 2:4])
            mask_teacher = torch.sigmoid(mask + mask_d)
            merged_teacher = warped_img0_teacher * mask_teacher + warped_img1_teacher * (1 - mask_teacher)
        else:
            flow_teacher = None
            merged_teacher = None
        for i in range(3):
            merged[i] = merged[i][0] * mask_list[i] + merged[i][1] * (1 - mask_list[i])
            if gt.shape[1] == 3:
                loss_mask = ((merged[i] - gt).abs().mean(1, True) > (merged_teacher - gt).abs().mean(1, True) + 0.01).float().detach()
                loss_distill += (((flow_teacher.detach() - flow_list[i]) ** 2).mean(1, True) ** 0.5 * loss_mask).mean()
        c0 = self.contextnet(img0, flow[:, :2])
        c1 = self.contextnet(img1, flow[:, 2:4])
        tmp = self.unet(img0, img1, warped_img0, warped_img1, mask, flow, c0, c1)
        res = tmp[:, :3] * 2 - 1
        merged[2] = torch.clamp(merged[2] + res, 0, 1)
        return flow_list, mask_list[2], merged, flow_teacher, merged_teacher, loss_distill, g


def load_pretrained(net, path):
    """Load RIFE paper weights into IFNetMV; only the gate is left at its initialisation."""
    sd = {k.replace('module.', ''): v for k, v in torch.load(path, map_location='cpu').items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith('gate.') for k in missing), (missing, unexpected)
    return net
