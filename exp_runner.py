import os
import time
import logging
import argparse
import numpy as np
import cv2 as cv
import trimesh
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from shutil import copyfile
from icecream import ic
from tqdm import tqdm
from pyhocon import ConfigFactory
from models.dataset import Dataset
from models.fields import RenderingNetwork, SDFNetwork, SingleVarianceNetwork, NeRF
from models.renderer import NeuSRenderer


class Runner:
    def __init__(self, conf_path, mode='train', case='CASE_NAME', is_continue=False):
        self.device = torch.device('cuda')

        # Configuration
        self.conf_path = conf_path
        f = open(self.conf_path)
        conf_text = f.read()
        conf_text = conf_text.replace('CASE_NAME', case)
        f.close()

        self.conf = ConfigFactory.parse_string(conf_text)
        self.conf['dataset.data_dir'] = self.conf['dataset.data_dir'].replace('CASE_NAME', case)
        self.base_exp_dir = self.conf['general.base_exp_dir']
        os.makedirs(self.base_exp_dir, exist_ok=True)
        self.dataset = Dataset(self.conf['dataset'])
        self.iter_step = 0

        # Training parameters
        self.end_iter = self.conf.get_int('train.end_iter')
        self.save_freq = self.conf.get_int('train.save_freq')
        self.report_freq = self.conf.get_int('train.report_freq')
        self.val_freq = self.conf.get_int('train.val_freq')
        self.val_mesh_freq = self.conf.get_int('train.val_mesh_freq')
        self.batch_size = self.conf.get_int('train.batch_size')
        self.validate_resolution_level = self.conf.get_int('train.validate_resolution_level')
        self.learning_rate = self.conf.get_float('train.learning_rate')
        self.learning_rate_alpha = self.conf.get_float('train.learning_rate_alpha')
        self.use_white_bkgd = self.conf.get_bool('train.use_white_bkgd')
        self.show_mesh_wireframe = self.conf.get_bool('train.show_mesh_wireframe', default=False)
        self.warm_up_end = self.conf.get_float('train.warm_up_end', default=0.0)
        self.anneal_end = self.conf.get_float('train.anneal_end', default=0.0)

        # Weights
        self.igr_weight = self.conf.get_float('train.igr_weight')  # λ₂: Eikonal (Eq.16)
        self.mask_weight = self.conf.get_float('train.mask_weight')
        # [ReNeuS] 新增：NeuS 原版無此參數。論文 Eq.13: L = L_color + λ₁ L_trans + λ₂ L_reg
        self.trans_weight = self.conf.get_float('train.trans_weight', default=0.1)
        self.trans_weight_end = self.conf.get_float('train.trans_weight_end', default=self.trans_weight)
        self.freespace_weight = self.conf.get_float('train.freespace_weight', default=0.0)
        self.is_continue = is_continue
        self.mode = mode
        self.model_list = []
        self.writer = None

        # Networks
        params_to_train = []
        self.nerf_outside = NeRF(**self.conf['model.nerf']).to(self.device)
        self.sdf_network = SDFNetwork(**self.conf['model.sdf_network']).to(self.device)
        self.deviation_network = SingleVarianceNetwork(**self.conf['model.variance_network']).to(self.device)
        self.color_network = RenderingNetwork(**self.conf['model.rendering_network']).to(self.device)
        # [ReNeuS] 與 NeuS 原版差異：
        # NeuS 原版將 nerf_outside 參數加入優化器，用於學習 NeRF++ 背景。
        # ReNeuS 論文 Sec 3.2 與 4.3 明確使用固定背景 C_out=[0.8,0.8,0.8]，
        # 因此不訓練 nerf_outside，避免網絡學習背景而非使用固定值。
        # params_to_train += list(self.nerf_outside.parameters())
        params_to_train += list(self.sdf_network.parameters())
        params_to_train += list(self.deviation_network.parameters())
        params_to_train += list(self.color_network.parameters())

        self.optimizer = torch.optim.Adam(params_to_train, lr=self.learning_rate)

        # [ReNeuS] 新增：從 dataset metadata 或 config 讀取容器參數
        # NeuS 原版不需要容器資訊，ReNeuS 需要容器 mesh 和 IOR 來做光線追蹤
        container_mesh_path = getattr(self.dataset, 'container_mesh_path', None)
        ior = getattr(self.dataset, 'ior', 1.5)
        max_bounces = self.conf.get_int('model.reneus.max_bounces', default=3) if 'model.reneus' in self.conf else 3
        enable_reflection = self.conf.get_bool('model.reneus.enable_reflection', default=True) if 'model.reneus' in self.conf else True
        
        # Override IOR from config if specified
        if 'model.reneus.ior' in self.conf:
            ior = self.conf.get_float('model.reneus.ior')

        # [ReNeuS] 與 NeuS 原版差異：傳入額外的容器/折射參數
        # scale_mat: 用於將 container_mesh 從 World Space 轉到 Normalized Space
        self.renderer = NeuSRenderer(self.nerf_outside,
                                     self.sdf_network,
                                     self.deviation_network,
                                     self.color_network,
                                     **self.conf['model.neus_renderer'],
                                     container_mesh_path=container_mesh_path,  # [ReNeuS] 新增
                                     ior=ior,                                  # [ReNeuS] 新增
                                     max_bounces=max_bounces,                  # [ReNeuS] 新增
                                     scale_mat=self.dataset.scale_mat,         # [ReNeuS] 新增
                                     enable_reflection=enable_reflection)       # [ReNeuS] 新增


        # Load checkpoint
        latest_model_name = None
        if is_continue:
            model_list_raw = os.listdir(os.path.join(self.base_exp_dir, 'checkpoints'))
            model_list = []
            for model_name in model_list_raw:
                if model_name[-3:] == 'pth' and int(model_name[5:-4]) <= self.end_iter:
                    model_list.append(model_name)
            model_list.sort()
            latest_model_name = model_list[-1]

        if latest_model_name is not None:
            logging.info('Find checkpoint: {}'.format(latest_model_name))
            self.load_checkpoint(latest_model_name)

        # Backup codes and configs for debug
        if self.mode[:5] == 'train':
            self.file_backup()

    def train(self):
        self.writer = SummaryWriter(log_dir=os.path.join(self.base_exp_dir, 'logs'))
        self.update_learning_rate()
        res_step = self.end_iter - self.iter_step
        image_perm = self.get_image_perm()

        for iter_i in tqdm(range(res_step)):
            data = self.dataset.gen_random_rays_at(image_perm[self.iter_step % len(image_perm)], self.batch_size)

            rays_o, rays_d, true_rgb, mask = data[:, :3], data[:, 3: 6], data[:, 6: 9], data[:, 9: 10]
            near, far = self.dataset.near_far_from_sphere(rays_o, rays_d)

            background_rgb = None
            if self.use_white_bkgd:
                # [ReNeuS] 與 NeuS 原版差異：
                # NeuS: background_rgb = torch.ones([1, 3])  ← 白色 [1,1,1]
                # ReNeuS: 論文 Sec 4.3 明確 C_out = [0.8, 0.8, 0.8] (before gamma correction)
                background_rgb = torch.tensor([[0.516, 0.516, 0.516]])

            # [ReNeuS Eq.14] 永遠使用真實 mask M_in（容器投影區域）
            # 論文: L_color = (1/|M_in|) Σ_{p∈M_in} ||C(p) - Ĉ(p)||
            mask = (mask > 0.5).float()

            mask_sum = mask.sum() + 1e-5
            render_out = self.renderer.render(rays_o, rays_d, near, far,
                                              background_rgb=background_rgb,
                                              cos_anneal_ratio=self.get_cos_anneal_ratio())

            color_fine = render_out['color_fine']
            s_val = render_out['s_val']
            cdf_fine = render_out['cdf_fine']
            gradient_error = render_out['gradient_error']
            weight_max = render_out['weight_max']
            weight_sum = render_out['weight_sum']

            # Loss
            color_error = (color_fine - true_rgb) * mask
            color_fine_loss = F.l1_loss(color_error, torch.zeros_like(color_error), reduction='sum') / mask_sum
            psnr = 20.0 * torch.log10(1.0 / (((color_fine - true_rgb)**2 * mask).sum() / (mask_sum * 3.0)).sqrt())

            eikonal_loss = gradient_error

            # [ReNeuS] 與 NeuS 原版差異：
            # NeuS: 有mask_loss
            # ReNeuS: 論文 Sec 4.3 明確移除 mask loss
            # mask_loss = F.binary_cross_entropy(weight_sum.clip(1e-3, 1.0 - 1e-3), mask)
            
            # [ReNeuS Eq.15] Transmittance Loss: L_trans = (1/|M_in|) Σ ||1-T_ℓ||
            # renderer 返回的是 sum，這裡除以 |M_in| 做 normalization
            trans_loss = render_out['trans_loss'] / mask_sum

            # trans_weight: linear decay from trans_weight → trans_weight_end,
            # finishing at trans_weight_decay_end fraction of training (default 1.0 = full training)
            decay_end = self.conf.get_float('train.trans_weight_decay_end', default=1.0)
            progress = min(self.iter_step / (self.end_iter * decay_end), 1.0)
            cur_trans_weight = self.trans_weight + (self.trans_weight_end - self.trans_weight) * progress

            # Free-space regularization: penalize SDF < 0 near container walls
            freespace_loss = torch.tensor(0.0, device=self.device)
            if self.freespace_weight > 0:
                fs_pts = self.renderer.sample_freespace_points(n_points=512, inner_ratio=0.3)
                if fs_pts is not None:
                    fs_sdf = self.sdf_network.sdf(fs_pts)  # (512, 1)
                    # Penalize negative SDF: L = mean(max(0, -sdf)^2)
                    freespace_loss = (torch.clamp(-fs_sdf, min=0.0) ** 2).mean()

            loss = color_fine_loss +\
                   eikonal_loss * self.igr_weight +\
                   trans_loss * cur_trans_weight +\
                   freespace_loss * self.freespace_weight

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            self.iter_step += 1

            self.writer.add_scalar('Loss/loss', loss, self.iter_step)
            self.writer.add_scalar('Loss/color_loss', color_fine_loss, self.iter_step)
            self.writer.add_scalar('Loss/eikonal_loss', eikonal_loss, self.iter_step)
            self.writer.add_scalar('Loss/trans_loss', trans_loss, self.iter_step)
            self.writer.add_scalar('Loss/freespace_loss', freespace_loss, self.iter_step)
            self.writer.add_scalar('Statistics/s_val', s_val.mean(), self.iter_step)
            self.writer.add_scalar('Statistics/cdf', (cdf_fine[:, :1] * mask).sum() / mask_sum, self.iter_step)
            self.writer.add_scalar('Statistics/weight_max', (weight_max * mask).sum() / mask_sum, self.iter_step)
            self.writer.add_scalar('Statistics/psnr', psnr, self.iter_step)
            self.writer.add_scalar('Statistics/trans_weight', cur_trans_weight, self.iter_step)

            if self.iter_step % self.report_freq == 0:
                print(self.base_exp_dir)
                print('iter:{:8>d} loss = {} lr={}'.format(self.iter_step, loss, self.optimizer.param_groups[0]['lr']))

            if self.iter_step % self.save_freq == 0:
                self.save_checkpoint()

            if self.iter_step % self.val_freq == 0:
                self.validate_image()

            if self.iter_step % self.val_mesh_freq == 0:
                self.validate_mesh()

            self.update_learning_rate()

            if self.iter_step % len(image_perm) == 0:
                image_perm = self.get_image_perm()

    def get_image_perm(self):
        return torch.randperm(self.dataset.n_images)

    def get_cos_anneal_ratio(self):
        if self.anneal_end == 0.0:
            return 1.0
        else:
            return np.min([1.0, self.iter_step / self.anneal_end])

    def update_learning_rate(self):
        if self.iter_step < self.warm_up_end:
            learning_factor = self.iter_step / self.warm_up_end
        else:
            alpha = self.learning_rate_alpha
            progress = (self.iter_step - self.warm_up_end) / (self.end_iter - self.warm_up_end)
            learning_factor = (np.cos(np.pi * progress) + 1.0) * 0.5 * (1 - alpha) + alpha

        for g in self.optimizer.param_groups:
            g['lr'] = self.learning_rate * learning_factor

    def file_backup(self):
        dir_lis = self.conf['general.recording']
        os.makedirs(os.path.join(self.base_exp_dir, 'recording'), exist_ok=True)
        for dir_name in dir_lis:
            cur_dir = os.path.join(self.base_exp_dir, 'recording', dir_name)
            os.makedirs(cur_dir, exist_ok=True)
            files = os.listdir(dir_name)
            for f_name in files:
                if f_name[-3:] == '.py':
                    copyfile(os.path.join(dir_name, f_name), os.path.join(cur_dir, f_name))

        copyfile(self.conf_path, os.path.join(self.base_exp_dir, 'recording', 'config.conf'))

    def load_checkpoint(self, checkpoint_name):
        checkpoint = torch.load(os.path.join(self.base_exp_dir, 'checkpoints', checkpoint_name), map_location=self.device)
        self.nerf_outside.load_state_dict(checkpoint['nerf'])
        self.sdf_network.load_state_dict(checkpoint['sdf_network_fine'])
        self.deviation_network.load_state_dict(checkpoint['variance_network_fine'])
        self.color_network.load_state_dict(checkpoint['color_network_fine'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.iter_step = checkpoint['iter_step']

        logging.info('End')

    def save_checkpoint(self):
        checkpoint = {
            'nerf': self.nerf_outside.state_dict(),
            'sdf_network_fine': self.sdf_network.state_dict(),
            'variance_network_fine': self.deviation_network.state_dict(),
            'color_network_fine': self.color_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'iter_step': self.iter_step,
        }

        os.makedirs(os.path.join(self.base_exp_dir, 'checkpoints'), exist_ok=True)
        torch.save(checkpoint, os.path.join(self.base_exp_dir, 'checkpoints', 'ckpt_{:0>6d}.pth'.format(self.iter_step)))

    def validate_image(self, idx=-1, resolution_level=-1):
        if idx < 0:
            idx = np.random.randint(self.dataset.n_images)

        print('Validate: iter: {}, camera: {}'.format(self.iter_step, idx))

        if resolution_level < 0:
            resolution_level = self.validate_resolution_level
        rays_o, rays_d = self.dataset.gen_rays_at(idx, resolution_level=resolution_level)
        H, W, _ = rays_o.shape
        rays_o = rays_o.reshape(-1, 3).split(self.batch_size)
        rays_d = rays_d.reshape(-1, 3).split(self.batch_size)

        out_rgb_fine = []
        out_rgb_internal = []
        out_normal_fine = []

        for rays_o_batch, rays_d_batch in zip(rays_o, rays_d):
            near, far = self.dataset.near_far_from_sphere(rays_o_batch, rays_d_batch)
            background_rgb = torch.tensor([[0.516, 0.516, 0.516]]) if self.use_white_bkgd else None

            render_out = self.renderer.render(rays_o_batch,
                                              rays_d_batch,
                                              near,
                                              far,
                                              cos_anneal_ratio=self.get_cos_anneal_ratio(),
                                              background_rgb=background_rgb,
                                              extract_inner_render=True)

            def feasible(key): return (key in render_out) and (render_out[key] is not None)

            if feasible('color_fine'):
                out_rgb_fine.append(render_out['color_fine'].detach().cpu().numpy())
            if feasible('inner_color_fine'):
                out_rgb_internal.append(render_out['inner_color_fine'].detach().cpu().numpy())
            if feasible('gradients') and feasible('weights'):
                # ret_gradients/ret_weights 維度為 [batch, n_samples]（coarse only）
                # n_samples = self.renderer.n_samples + self.renderer.n_importance
                n_samples = self.renderer.n_samples
                normals = render_out['gradients'] * render_out['weights'][:, :n_samples, None]
                if feasible('inside_sphere'):
                    normals = normals * render_out['inside_sphere'][..., None]
                normals = normals.sum(dim=1).detach().cpu().numpy()
                out_normal_fine.append(normals)
            del render_out

        img_fine = None
        img_internal = None
        if len(out_rgb_fine) > 0:
            # RGB→BGR: renderer 輸出 RGB，但 cv.imwrite 需要 BGR
            img_fine = (np.concatenate(out_rgb_fine, axis=0).reshape([H, W, 3, -1]) * 256).clip(0, 255)
            img_fine = img_fine[:, :, ::-1, :]  # RGB → BGR
            img_internal = (np.concatenate(out_rgb_internal, axis=0).reshape([H, W, 3, -1]) * 256).clip(0, 255)
            img_internal = img_internal[:, :, ::-1, :]  # RGB → BGR

        normal_img = None
        if len(out_normal_fine) > 0:
            normal_img = np.concatenate(out_normal_fine, axis=0)
            rot = np.linalg.inv(self.dataset.pose_all[idx, :3, :3].detach().cpu().numpy())
            normal_img = (np.matmul(rot[None, :, :], normal_img[:, :, None])
                          .reshape([H, W, 3, -1]) * 128 + 128).clip(0, 255)

        os.makedirs(os.path.join(self.base_exp_dir, 'validations_fine'), exist_ok=True)
        os.makedirs(os.path.join(self.base_exp_dir, 'normals'), exist_ok=True)

        # [ReNeuS] 投影 container mesh 邊線到 img_fine（中間那格），方便觀察 mesh 對齊
        def draw_mesh_wireframe(img_bgr, mesh, intrinsics, w2c, res_level, color=(0, 200, 0), alpha=0.6):
            """將 mesh 的 edges_unique 投影到圖像上，以半透明線條繪製。"""
            if mesh is None:
                return img_bgr
            overlay = img_bgr.copy()
            # 相機內參（縮放至 resolution_level）
            K = intrinsics.detach().cpu().numpy().copy()
            K[0] /= res_level   # fx, cx
            K[1] /= res_level   # fy, cy
            # w2c [4x4]
            R = w2c[:3, :3].detach().cpu().numpy()
            t = w2c[:3, 3].detach().cpu().numpy()
            # mesh 頂點 (N, 3) → 投影到圖像
            verts = np.array(mesh.vertices, dtype=np.float64)            # (N, 3) normalized space
            verts_cam = (R @ verts.T).T + t[None, :]                    # (N, 3) camera space
            # 過濾在相機前方的頂點
            in_front = verts_cam[:, 2] > 1e-4
            # 投影：u = fx*(X/Z) + cx, v = fy*(Y/Z) + cy
            u = (K[0, 0] * verts_cam[:, 0] / np.where(verts_cam[:, 2] > 1e-8, verts_cam[:, 2], 1e-8)
                 + K[0, 2]).astype(np.float32)
            v = (K[1, 1] * verts_cam[:, 1] / np.where(verts_cam[:, 2] > 1e-8, verts_cam[:, 2], 1e-8)
                 + K[1, 2]).astype(np.float32)
            H_img, W_img = img_bgr.shape[:2]
            edges = mesh.edges_unique   # (E, 2)
            for e in edges:
                i0, i1 = e
                # 兩端點都要在相機前方
                if not (in_front[i0] and in_front[i1]):
                    continue
                p0 = (int(round(u[i0])), int(round(v[i0])))
                p1 = (int(round(u[i1])), int(round(v[i1])))
                # 至少一端在圖像範圍內才畫
                def in_img(p): return 0 <= p[0] < W_img and 0 <= p[1] < H_img
                if not (in_img(p0) or in_img(p1)):
                    continue
                cv.line(overlay, p0, p1, color, 1, cv.LINE_AA)
            return cv.addWeighted(overlay, alpha, img_bgr, 1 - alpha, 0)

        for i in range(img_fine.shape[-1]):
            if len(out_rgb_fine) > 0:
                fine_panel = img_fine[..., i].copy()
                # 在中間那格（img_fine）上畫 mesh 邊線
                if (self.show_mesh_wireframe
                        and self.renderer.container_mesh is not None
                        and hasattr(self.renderer.container_mesh, 'edges_unique')):
                    fine_panel = draw_mesh_wireframe(
                        fine_panel,
                        self.renderer.container_mesh,
                        self.dataset.intrinsics_all[idx],
                        self.dataset.pose_all[idx],
                        resolution_level
                    )
                cv.imwrite(os.path.join(self.base_exp_dir,
                                        'validations_fine',
                                        '{:0>8d}_{}_{}.png'.format(self.iter_step, i, idx)),
                           np.concatenate([img_internal[..., i],
                                           fine_panel,
                                           self.dataset.image_at(idx, resolution_level=resolution_level)]))
            if len(out_normal_fine) > 0:
                cv.imwrite(os.path.join(self.base_exp_dir,
                                        'normals',
                                        '{:0>8d}_{}_{}.png'.format(self.iter_step, i, idx)),
                           normal_img[..., i])

    def render_novel_image(self, idx_0, idx_1, ratio, resolution_level, inner_only=False):
        """
        Interpolate view between two cameras.
        inner_only: if True, render without glass refraction (inner render).
        """
        rays_o, rays_d = self.dataset.gen_rays_between(idx_0, idx_1, ratio, resolution_level=resolution_level)
        H, W, _ = rays_o.shape
        rays_o = rays_o.reshape(-1, 3).split(self.batch_size)
        rays_d = rays_d.reshape(-1, 3).split(self.batch_size)

        out_rgb_fine = []
        for rays_o_batch, rays_d_batch in zip(rays_o, rays_d):
            near, far = self.dataset.near_far_from_sphere(rays_o_batch, rays_d_batch)
            background_rgb = torch.tensor([[0.516, 0.516, 0.516]]) if self.use_white_bkgd else None

            render_out = self.renderer.render(rays_o_batch,
                                              rays_d_batch,
                                              near,
                                              far,
                                              cos_anneal_ratio=self.get_cos_anneal_ratio(),
                                              background_rgb=background_rgb,
                                              extract_inner_render=inner_only)

            if inner_only and 'inner_color_fine' in render_out:
                out_rgb_fine.append(render_out['inner_color_fine'].detach().cpu().numpy())
            else:
                out_rgb_fine.append(render_out['color_fine'].detach().cpu().numpy())

            del render_out

        img_fine = (np.concatenate(out_rgb_fine, axis=0).reshape([H, W, 3]) * 256).clip(0, 255).astype(np.uint8)
        img_fine = img_fine[:, :, ::-1]  # RGB → BGR for cv.VideoWriter
        return img_fine

    def validate_mesh(self, world_space=False, resolution=64, threshold=0.0):
        bound_min = torch.tensor(self.dataset.object_bbox_min, dtype=torch.float32)
        bound_max = torch.tensor(self.dataset.object_bbox_max, dtype=torch.float32)

        vertices, triangles =\
            self.renderer.extract_geometry(bound_min, bound_max, resolution=resolution, threshold=threshold)
        os.makedirs(os.path.join(self.base_exp_dir, 'meshes'), exist_ok=True)

        if world_space:
            vertices = vertices * self.dataset.scale_mats_np[0][0, 0] + self.dataset.scale_mats_np[0][:3, 3][None]

        mesh = trimesh.Trimesh(vertices, triangles)
        mesh.export(os.path.join(self.base_exp_dir, 'meshes', '{:0>8d}.ply'.format(self.iter_step)))

        logging.info('End')

    def interpolate_view(self, img_idx_0, img_idx_1, inner_only=False):
        images = []
        n_frames = 60
        for i in range(n_frames):
            print(i)
            images.append(self.render_novel_image(img_idx_0,
                                                  img_idx_1,
                                                  np.sin(((i / n_frames) - 0.5) * np.pi) * 0.5 + 0.5,
                          resolution_level=4,
                          inner_only=inner_only))
        for i in range(n_frames):
            images.append(images[n_frames - i - 1])

        fourcc = cv.VideoWriter_fourcc(*'mp4v')
        suffix = '_inner' if inner_only else ''
        video_dir = os.path.join(self.base_exp_dir, 'render')
        os.makedirs(video_dir, exist_ok=True)
        h, w, _ = images[0].shape
        writer = cv.VideoWriter(os.path.join(video_dir,
                                             '{:0>8d}_{}_{}{}.mp4'.format(self.iter_step, img_idx_0, img_idx_1, suffix)),
                                fourcc, 30, (w, h))

        for image in images:
            writer.write(image)

        writer.release()


if __name__ == '__main__':
    print('Hello Wooden')

    torch.set_default_tensor_type('torch.cuda.FloatTensor')

    FORMAT = "[%(filename)s:%(lineno)s - %(funcName)20s() ] %(message)s"
    logging.basicConfig(level=logging.DEBUG, format=FORMAT)

    parser = argparse.ArgumentParser()
    parser.add_argument('--conf', type=str, default='./confs/base.conf')
    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--mcube_threshold', type=float, default=0.0)
    parser.add_argument('--is_continue', default=False, action="store_true")
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--case', type=str, default='')

    args = parser.parse_args()

    torch.cuda.set_device(args.gpu)
    runner = Runner(args.conf, args.mode, args.case, args.is_continue)

    if args.mode == 'train':
        runner.train()
    elif args.mode == 'validate_mesh':
        runner.validate_mesh(world_space=True, resolution=512, threshold=args.mcube_threshold)
    elif args.mode.startswith('interpolate'):  # Interpolate views given two image indices
        parts = args.mode.split('_')
        # interpolate_<idx0>_<idx1> or interpolate_inner_<idx0>_<idx1>
        inner_only = 'inner' in parts
        nums = [int(p) for p in parts if p.isdigit()]
        img_idx_0, img_idx_1 = nums[0], nums[1]
        runner.interpolate_view(img_idx_0, img_idx_1, inner_only=inner_only)
