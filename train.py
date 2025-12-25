#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
import torch.nn.functional as F
from random import choice, randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
import yaml
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.find_camera_groups2 import generate_cemera_associations, load_sorted_angle_associations
from utils.schedule_utils import TrainingScheduler
from FastLanczos import lanczos_resample

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def compute_image_gradient(image):
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=image.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=image.device).view(1, 1, 3, 3)

    sobel_x = sobel_x.repeat(3, 1, 1, 1)
    sobel_y = sobel_y.repeat(3, 1, 1, 1)

    G_x = F.conv2d(image, sobel_x, padding=1, groups=3)
    G_y = F.conv2d(image, sobel_y, padding=1, groups=3)

    G = torch.sqrt(G_x**2 + G_y**2)

    return G

def clean_optimizer_state(optimizer):
    # 获取所有当前存在的参数
    all_params = set(p for group in optimizer.param_groups for p in group['params'])
    # 获取优化器状态字典
    optimizer_state = optimizer.state
    # 清理状态字典中不再存在的参数
    keys_to_remove = [k for k in optimizer_state.keys() if k not in all_params]
    for k in keys_to_remove:
        del optimizer_state[k]

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, args,camera_list_file=None):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    batch_size = args.bs if hasattr(args, 'bs') else 2
    tb_writer = prepare_output_and_logger(dataset)
    file_path = os.path.join(dataset.model_path, "cameras_associations.txt")
    if not os.path.exists(file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        print(dataset.source_path)
        generate_cemera_associations(dataset.source_path, file_path,camera_list_file)
    
    max_angle_association = load_sorted_angle_associations(file_path)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians,camera_list_file)
    tb_writer = prepare_output_and_logger(dataset)

    init_appearance_lr = 0.005
    final_appearance_lr = 0.0005


    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()

    # Initialize Ws_dict and Qs_dict only if --QW is enabled
    if args.QW:
        Ws_dict = {}
        Qs_dict = {}
        for cam in train_cameras:
            cam_id = cam.image_name
            Ws_dict[cam_id] = torch.eye(3).to("cuda").requires_grad_(True)
            Qs_dict[cam_id] = torch.zeros(3).to("cuda").requires_grad_(True)
        if eval:
            for cam in test_cameras:
                cam_id = cam.image_name  # 获取相机的 ID
                Ws_dict[cam_id] = torch.eye(3).to("cuda").requires_grad_(True)
                Qs_dict[cam_id] = torch.zeros(3).to("cuda").requires_grad_(True)
    
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        if args.QW:
            loaded_params = torch.load(
                os.path.join(scene.model_path, "appearance500.pt"))
            Ws_dict = loaded_params['Ws']
            Qs_dict = loaded_params['Qs']

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    optim_start = torch.cuda.Event(enable_timing = True)
    optim_end = torch.cuda.Event(enable_timing = True)
    total_time = 0.0

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    # viewpoint_stack = scene.getTrainCameras().copy()
    # viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    if not args.pixel:
        opt.depth_threshold = -1

    if args.dash:
        scheduler = TrainingScheduler(opt, pipe, gaussians, 
                                  [cam.original_image for cam in scene.getTrainCameras()])
        render_scale = scheduler.get_res_scale(1)

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Initialize lambda_w only if --QW is enabled
        lambda_w = 0.0
        if args.QW:
            lambda_w = 0.1
            if iteration > 7000:
                lambda_w = 0.05
            if iteration > 15000:
                lambda_w = 0.001
        
        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        cam_list= []
        all_params = []  # 用于存储所有相机的 Ws 和 Qs 参数
        selected_index_list = []
        total_loss = 0
        current_sorted_id = 0
        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_stack_copy = viewpoint_stack.copy()
        index = randint(0, len(viewpoint_stack) - 1)
        viewpoint_cam = viewpoint_stack.pop(index)
        selected_index = viewpoint_cam.image_name
        cam_list.append(viewpoint_cam)
        selected_index_list.append(selected_index)  # 保存第一个相机的图像名

        if batch_size >= 1:
            for _ in range(batch_size - 1):
                found = False
                selected_index1 = None
                viewpoint_cam1 = None

                # 尝试从当前current_sorted_id开始顺序查找，防止索引超出max_angle_association的范围
                while current_sorted_id < len(max_angle_association[selected_index]) and not args.random:
                    
                    candidate = max_angle_association[selected_index][current_sorted_id]
                    
                    # 在viewpoint_stack_copy中查找候选相机
                    for cam in viewpoint_stack_copy:
                        if cam.image_name == candidate:
                            selected_index1 = candidate
                            viewpoint_cam1 = cam
                            found = True
                            break
                    if found:
                        current_sorted_id += 1  # 下次从下一个位置开始查找
                        break
                    else:
                        current_sorted_id += 1  # 继续检查下一个sorted_id

                # 如果顺序查找未找到且已超max_sorted_id，随机选择
                if not found:
                    # 确保viewpoint_stack_copy非空
                    print(f"Warning: No associated camera found for {selected_index} in max_angle_association, selecting random camera.")
                    if viewpoint_stack_copy:
                        viewpoint_cam1 = choice(viewpoint_stack_copy)
                        selected_index1 = viewpoint_cam1.image_name
                    else:
                        raise ValueError("viewpoint_stack_copy is empty, cannot select random camera")

                # 添加结果到列表
                selected_index_list.append(selected_index1)
                cam_list.append(viewpoint_cam1)

            for viewpoint_cam in reversed(cam_list):
                selected_index = viewpoint_cam.image_name
                Ws_index = None
                Qs_index = None
                if args.QW:
                    Ws_index = Ws_dict[selected_index].clone().detach().requires_grad_(True)
                    Qs_index = Qs_dict[selected_index].clone().detach().requires_grad_(True)
                    all_params.extend([Ws_index, Qs_index])

                # Render
                if (iteration - 1) == debug_from:
                    pipe.debug = True

                bg = torch.rand((3), device="cuda") if opt.random_background else background

                gt_image = viewpoint_cam.original_image.cuda()
                if args.dash and render_scale > 1:
                    gt_image = lanczos_resample(gt_image.permute(1, 2, 0), scale_factor=render_scale).permute(2, 0, 1)
                

                render_pkg = render(viewpoint_cam, gaussians, pipe, bg, depth_threshold = opt.depth_threshold * scene.cameras_extent, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE, render_size=gt_image.shape[-2:])
                image, viewspace_point_tensor, visibility_filter, radii, scaling = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"], render_pkg["scaling"]

                # Apply Ws and Qs transformation only if --QW is enabled
                if args.QW:
                    image = torch.einsum('ij,jkl->ikl', Ws_index, image) + Qs_index[:, None, None]
                # if viewpoint_cam.alpha_mask is not None:
                #     alpha_mask = viewpoint_cam.alpha_mask.cuda()
                #     # 确保alpha_mask的尺寸与image匹配
                #     if render_scale > 1 and args.dash:
                #         alpha_mask = lanczos_resample(alpha_mask.permute(1, 2, 0), scale_factor=render_scale).permute(2, 0, 1)
                    
                #     # 检查尺寸是否匹配
                #     if alpha_mask.shape[-2:] != image.shape[-2:]:
                #         # 如果尺寸不匹配，使用插值调整alpha_mask到正确尺寸
                #         alpha_mask = torch.nn.functional.interpolate(
                #             alpha_mask.unsqueeze(0), 
                #             size=image.shape[-2:], 
                #             mode='bilinear', 
                #             align_corners=False
                #         ).squeeze(0)
                    
                #     # 确保alpha_mask是单通道，并广播到与image相同的形状
                #     if alpha_mask.shape[0] == 1:
                #         alpha_mask = alpha_mask.expand_as(image)
                #     else:
                #         # 如果alpha_mask不是单通道，取第一个通道并广播
                #         alpha_mask = alpha_mask[0:1].expand_as(image)
                    
                #     image *= alpha_mask
                


                # Loss
                
                # Calculate regularizer_w only if --QW is enabled
                regularizer_w = 0.0
                if args.QW:
                    regularizer_w = lambda_w * torch.norm(Ws_index - torch.diag(torch.diagonal(Ws_index)).to("cuda"), p='fro')
                
                scaling_reg = scaling.prod(dim=1).mean()
                variance_loss = torch.mean(torch.var(scaling, dim=1))
                Ll1 = l1_loss(image, gt_image)
                if FUSED_SSIM_AVAILABLE:
                    ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
                else:
                    ssim_value = ssim(image, gt_image)
                image0 = gt_image.unsqueeze(0)
                image_gradient = compute_image_gradient(image0)
                beta = 0.05 
                phi_uv = 1 + beta * torch.norm(image_gradient, p=2, dim=1, keepdim=True)
                weighted_L1_loss = torch.mean(phi_uv * Ll1)

                loss = (1.0 - opt.lambda_dssim) * weighted_L1_loss + opt.lambda_dssim * (1.0 - ssim_value) + 0.01*scaling_reg + 0.05 * variance_loss + regularizer_w
                
                # Depth regularization
                Ll1depth_pure = 0.0
                if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
                    invDepth = render_pkg["depth"]
                    mono_invdepth = viewpoint_cam.invdepthmap.cuda()
                    depth_mask = viewpoint_cam.depth_mask.cuda()

                    Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
                    Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
                    loss += Ll1depth
                    Ll1depth = Ll1depth.item()
                else:
                    Ll1depth = 0
                
                total_loss += loss
        # Add appearance parameter group only if --QW is enabled
        if args.QW:
            appearance_lr = init_appearance_lr*(1-iteration/opt.iterations)
            new_param_group = {
                'params': all_params,
                'lr': appearance_lr,
                'view_specific': True  # 添加标记，便于识别
            }
            gaussians.optimizer.add_param_group(new_param_group)
       

        total_loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            iter_time = iter_start.elapsed_time(iter_end)
            if args.QW:
                training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp, Ws_dict, Qs_dict)
            else:
                training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp, None, None)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            optim_start.record()

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                if args.pixel:
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter, render_pkg["pixels"])
                else:
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    if args.dash:
                        # Apply DashGaussian primitive scheduler to control densification.
                        densify_rate = scheduler.get_densify_rate(iteration, gaussians.get_xyz.shape[0], render_scale)
                        momentum_add = gaussians.prune_and_densify(opt.densify_grad_threshold, 0.005, scene.cameras_extent, 
                                                                size_threshold, radii, densify_rate=densify_rate)
                        # Update max_n_gaussian
                        scheduler.update_momentum(momentum_add)
                        # Update render scale based on the DashGaussian resolution scheduler. 
                        render_scale = scheduler.get_res_scale(iteration)

                    else:    
                        gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)
            
            
            optim_end.record()
            torch.cuda.synchronize()
            optim_time = optim_start.elapsed_time(optim_end)
            total_time += (iter_time + optim_time) / 1e3
            
            # Update Ws and Qs only if --QW is enabled
            if args.QW:
                for i, selected_index in enumerate(selected_index_list):
                    Ws_dict[selected_index].copy_(all_params[2 * i])  # Ws_index for the camera at index `i`
                    Qs_dict[selected_index].copy_(all_params[2 * i + 1])  # Qs_index for the camera at index `i`
                

            if (iteration in checkpoint_iterations):
                if args.QW:
                    gaussians.optimizer.param_groups = [g for g in gaussians.optimizer.param_groups if
                                      'view_specific' not in g]
                    # 清理优化器状态
                    clean_optimizer_state(gaussians.optimizer)
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
                if args.QW:
                    torch.save({'Ws': Ws_dict, 'Qs': Qs_dict}, scene.model_path + "/appearance" + str(iteration) + ".pt")

        if args.QW:
            gaussians.optimizer.param_groups = [g for g in gaussians.optimizer.param_groups if 'view_specific' not in g]
            torch.save({'Ws': Ws_dict, 'Qs': Qs_dict}, scene.model_path + "/appearance.pt")

    with open(os.path.join(scene.model_path, "TRAIN_INFO"), "w+") as f:
        f.write("Training Time: {:.2f} seconds, {:.2f} minutes\n".format(total_time, total_time / 60.))
        f.write("GS Number: {}\n".format(gaussians.get_xyz.shape[0]))

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp, Ws_dict, Qs_dict):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    # Apply Ws and Qs transformation only if they are provided (--QW enabled)
                    if Ws_dict is not None and Qs_dict is not None:
                        W = Ws_dict[viewpoint.image_name]
                        Q = Qs_dict[viewpoint.image_name]
                        image = torch.einsum('ij,jkl->ikl', W, image) + Q[:, None, None]
                        image = torch.clamp(image, 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6010)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument('--QW', action='store_true', default=False, help='Enable color mapping strategy with Ws and Qs parameters')
    parser.add_argument('--bs', type=int, default=1, help='Batch size for training')
    parser.add_argument('--pixel',  action='store_true', default=False, help='Enable pixel strategy for densification')
    parser.add_argument('--random',  action='store_true', default=False, help='Enable random select strategy for camera selection')
    parser.add_argument('--dash',  action='store_true', default=False, help='Enable dash strategy for training')
    parser.add_argument("--camera_list", type=str, default=None, help="Path to camera list file")  # ✅ 新增参数
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    

    # 3️⃣ 先解析 config 参数（仅解析 --config，不解析其他参数）
    temp_args, _ = parser.parse_known_args(sys.argv[1:])
    
    # 4️⃣ 如果提供了 YAML 配置文件，加载并设置默认值
    if temp_args.config:
        with open(temp_args.config, "r") as f:
            config_dict = yaml.safe_load(f)
        # YAML 中的参数作为默认值，命令行仍可覆盖
        parser.set_defaults(**config_dict)

    # 5️⃣ 正式解析命令行参数（命令行优先覆盖 YAML 默认值）
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # ✅ 使用命令行或配置文件中的 camera_list 参数
    camera_list_file = args.camera_list

    training(lp.extract(args), 
             op.extract(args), 
             pp.extract(args), 
             args.test_iterations, 
             args.save_iterations, 
             args.checkpoint_iterations, 
             args.start_checkpoint, 
             args.debug_from, 
             args,
             camera_list_file)

    # All done
    print("\nTraining complete.")
