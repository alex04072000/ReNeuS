"""Render novel trajectory from transforms_video.json."""
import torch, os, sys, cv2 as cv, numpy as np, json, logging, argparse
from tqdm import tqdm

torch.set_default_tensor_type('torch.cuda.FloatTensor')
FORMAT = "[%(filename)s:%(lineno)s - %(funcName)20s() ] %(message)s"
logging.basicConfig(level=logging.WARNING, format=FORMAT)

from exp_runner import Runner

parser = argparse.ArgumentParser()
parser.add_argument('--conf', type=str, required=True)
parser.add_argument('--case', type=str, default='lego_Twbg')
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--video_json', type=str, default='transforms_video.json')
parser.add_argument('--resolution_level', type=int, default=1)
parser.add_argument('--inner_only', action='store_true', help='Render without glass refraction')
args = parser.parse_args()

torch.cuda.set_device(args.gpu)

# Load runner (with checkpoint)
runner = Runner(args.conf, 'train', args.case, is_continue=True)
dataset = runner.dataset

# Load video trajectory poses
video_json_path = os.path.join(dataset.data_dir, args.video_json)
with open(video_json_path) as f:
    video_meta = json.load(f)

frames = video_meta['frames']
n_frames = len(frames)
print(f"Rendering {n_frames} frames from {video_json_path}")

# Build intrinsics (same as dataset)
fx = video_meta['fl_x']
fy = video_meta['fl_y']
cx = video_meta['cx']
cy = video_meta['cy']
W = int(video_meta['w'])
H = int(video_meta['h'])

K = np.array([
    [fx,  0, cx, 0],
    [ 0, fy, cy, 0],
    [ 0,  0,  1, 0],
    [ 0,  0,  0, 1],
], dtype=np.float32)

# Use same scale_mat as dataset
scale_mat = dataset.scale_mat

# Output dir
suffix = '_inner' if args.inner_only else ''
out_dir = os.path.join(runner.base_exp_dir, f'render_video{suffix}')
os.makedirs(out_dir, exist_ok=True)

l = args.resolution_level
H_render = H // l
W_render = W // l

# Build pixel grid once
tx = torch.linspace(0, W - 1, W_render, device=dataset.device)
ty = torch.linspace(0, H - 1, H_render, device=dataset.device)
pixels_x, pixels_y = torch.meshgrid(tx, ty)
p = torch.stack([pixels_x, pixels_y, torch.ones_like(pixels_y)], dim=-1)  # (W_r, H_r, 3)

# Intrinsics inverse (for unprojection)
K_inv = torch.from_numpy(np.linalg.inv(K[:3, :3])).float().to(dataset.device)
p_cam = torch.matmul(K_inv[None, None, :3, :3], p[:, :, :, None]).squeeze()  # (W_r, H_r, 3)

background_rgb = torch.tensor([[0.516, 0.516, 0.516]]) if runner.use_white_bkgd else None

# Render each frame
all_images = []
for fi, frame in enumerate(tqdm(frames)):
    # Parse pose: NeRF c2w → normalized w2c (same as dataset loader)
    c2w_nerf = np.array(frame['transform_matrix'], dtype=np.float32)
    flip = np.diag([1., -1., -1., 1.]).astype(np.float32)
    w2c_cv = flip @ np.linalg.inv(c2w_nerf)

    P_norm = (K @ w2c_cv @ scale_mat)[:3, :4]
    _, R_dec, t_dec = cv.decomposeProjectionMatrix(P_norm)[:3]
    cam_center = (t_dec[:3] / t_dec[3])[:, 0]

    c2w_norm = np.eye(4, dtype=np.float32)
    c2w_norm[:3, :3] = R_dec.T
    c2w_norm[:3, 3] = cam_center
    w2c_norm = np.linalg.inv(c2w_norm).astype(np.float32)

    R = torch.from_numpy(w2c_norm[:3, :3]).float().to(dataset.device)
    t = torch.from_numpy(w2c_norm[:3, 3]).float().to(dataset.device)

    # Generate rays
    rays_v = torch.matmul(R.T[None, None], p_cam[:, :, :, None]).squeeze()
    rays_v = rays_v / torch.linalg.norm(rays_v, ord=2, dim=-1, keepdim=True)
    rays_o = (R.T @ (-t)).expand(rays_v.shape)

    # Transpose to (H, W, 3)
    rays_o = rays_o.transpose(0, 1)
    rays_v = rays_v.transpose(0, 1)

    # Render in batches
    rays_o_flat = rays_o.reshape(-1, 3).split(runner.batch_size)
    rays_d_flat = rays_v.reshape(-1, 3).split(runner.batch_size)

    out_rgb = []
    for ro, rd in zip(rays_o_flat, rays_d_flat):
        near, far = dataset.near_far_from_sphere(ro, rd)
        render_out = runner.renderer.render(
            ro, rd, near, far,
            cos_anneal_ratio=runner.get_cos_anneal_ratio(),
            background_rgb=background_rgb,
            extract_inner_render=args.inner_only
        )
        if args.inner_only and 'inner_color_fine' in render_out:
            out_rgb.append(render_out['inner_color_fine'].detach().cpu().numpy())
        else:
            out_rgb.append(render_out['color_fine'].detach().cpu().numpy())
        del render_out

    img = (np.concatenate(out_rgb, axis=0).reshape([H_render, W_render, 3]) * 256).clip(0, 255).astype(np.uint8)
    img_bgr = img[:, :, ::-1]  # RGB → BGR
    cv.imwrite(os.path.join(out_dir, f'{fi:04d}.png'), img_bgr)
    all_images.append(img_bgr)

# Write video
fourcc = cv.VideoWriter_fourcc(*'mp4v')
video_path = os.path.join(out_dir, 'video.mp4')
writer = cv.VideoWriter(video_path, fourcc, 30, (W_render, H_render))
for img in all_images:
    writer.write(img)
writer.release()

print(f"Done! {n_frames} frames saved to {out_dir}")
print(f"Video: {video_path}")
