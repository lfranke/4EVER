"""FEVER4D/Trainer.py"""

import torch

import Framework
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, TemporalPointCloud, apply_background_color
from Logging import Logger
from Methods.Base.GuiTrainer import GuiTrainer
from Methods.Base.utils import pre_training_callback, training_callback, post_training_callback
from Methods.FEVER4D.Loss import FEVER4DLoss
from Methods.FEVER4D.utils import enable_expandable_segments, carve, EllipsoidalPointCloud4D
from Optim.knn_utils import compute_knn_distances
from Optim.point_cloud_utils import compute_dense_4d_point_cloud
from Optim.Samplers.DatasetSamplers import DatasetSampler, TemporalDatasetSampler
from Optim.Samplers.TorchLoader import get_batch_iterator, get_torch_dataloader


@Framework.Configurable.configure(
    NUM_ITERATIONS=30_000,
    BATCH_SIZE=1,
    BATCH_SAMPLING_MODE='distinct',  # 'random', 'distinct' (unique timestamps per batch), or 'stratified' (one per contiguous time range)
    DENSIFICATION_MODE='confidence',  # 'adc', 'mcmc', or 'confidence'
    DENSIFICATION_START_ITERATION=600,  # while official code states 500, densification actually starts at 600 there
    DENSIFICATION_END_ITERATION=24_900,  # should be set to 14900 when using ADC; while official code states 15000, densification actually stops at 14900 there
    DENSIFICATION_INTERVAL=100,
    MAX_PRIMITIVES=1_000_000,  # not used with ADC
    MORTON_ORDERING_INTERVAL=5_000,  # lowering to 2500 or 1000 may improve performance when number of primitives is high
    MORTON_ORDERING_END_ITERATION=25_000,  # should be set to 15000 when using ADC
    DENSIFICATION_MIN_OPACITY=0.005,  # primitives below this opacity are pruned or relocated
    ADC=Framework.ConfigParameterList(
        GRAD_THRESHOLD=0.0002,
        PERCENT_DENSE=0.01,
        OPACITY_RESET_INTERVAL=3_000,
        EXTRA_OPACITY_RESET_ITERATION=500,
    ),
    MCMC=Framework.ConfigParameterList(
        ADD_NOISE=True,  # opacity-gated position noise after every optimizer step
    ),
    CONFIDENCE=Framework.ConfigParameterList(
        RELOCATION_INTERVAL=400,  # iterations between relocations, counted from the densification start
        COLOR_INITIALIZATION_ITERATIONS=400,  # iterations a relocated primitive awaits color initialization
        RELOCATE_HUGE_FAINT_PRIMITIVES=True,  # also relocates huge low-density primitives
    ),
    LONG_AXIS_SPLIT=False,  # tiles split, relocated and added primitives along the longest axis of their elongated source instead of stacking them (see https://arxiv.org/abs/2508.12313)
    USE_3D_FILTER=True,  # lower-bounds the primitive radii by one pixel at the closest training camera (see appendix of https://arxiv.org/abs/2602.09999)
    USE_TEMPORAL_FILTER=True,  # primitives span at least two frames to avoid temporal aliasing
    USE_RANDOM_BACKGROUND_COLOR=False,  # prevents the model from overfitting to the background color
    FIT_UNSEEN_CAMERA_PPISP=True,  # if True, PPISP is fitted to the test cameras unseen during training (e.g., N3DV cam00) for 5000 steps after training
    INITIALIZATION=Framework.ConfigParameterList(
        IGNORE_DATASET=False,  # if True, the point cloud from the dataset will be ignored
        USE_DENSE=True,  # if True, triangulates the moving content per keyframe with velocities (static points: the dataset's or triangulated plates)
        N_RANDOM_POINTS=100_000,  # number of random points to be sampled within the scene bounding box
        ENABLE_CARVING=True,  # removes random points that are never in-frustum in any training view
        CARVING_IN_ALL_FRUSTUMS=False,  # removes random points not in-frustum in all views
        CARVING_ENFORCE_ALPHA=False,  # removes random points that project to a pixel with alpha=0 in any view where the point is in-frustum
    ),
    LOSS=Framework.ConfigParameterList(
        LAMBDA_L1=0.8,  # weight for the per-pixel L1 loss on the rgb image
        LAMBDA_DSSIM=0.2,  # weight for the DSSIM loss on the rgb image
        LAMBDA_OPACITY_REGULARIZATION=0.01,  # should be set to 0.0 when using ADC (0.001 with core regularization)
        LAMBDA_SCALE_REGULARIZATION=0.01,  # should be set to 0.0 when using ADC
        REGULARIZATION_END_ITERATION=25_000,  # end of the opacity and scale regularization
        LAMBDA_DISTORTION=0.0,  # weight for the mip-NeRF 360 distortion loss over the core (RENDER_MODE 3 or 4)
        LAMBDA_COLOR_VARIANCE=0.0,  # weight for the color variance loss (CoMe, https://arxiv.org/abs/2603.24725; RENDER_MODE 0, 3, or 4)
        COLOR_VARIANCE_START_ITERATION=20_000,  # start of the color variance loss (SteadySplats, https://arxiv.org/abs/2610.05576)
        DISTORTION_S_SCALE=10000.0,  # zip-NeRF power-transform scale mapping ray t to the bounded distortion coordinate
        DISTORTION_NORMALIZE=True,  # normalize core weights inside the loss (removes the shrink-the-core incentive of the raw loss)
    ),
    OPTIMIZER=Framework.ConfigParameterList(
        LEARNING_RATE_MEANS_INIT=0.00016,
        LEARNING_RATE_MEANS_FINAL=0.0000016,
        LEARNING_RATE_MEANS_MAX_STEPS=30_000,
        LEARNING_RATE_TEMPORAL_MEANS=0.01,  # in frames per step (not decayed)
        LEARNING_RATE_SCALES=0.005,
        LEARNING_RATE_ROTATIONS=0.001,
        LEARNING_RATE_OPACITIES=0.025,  # use 0.05 with MCMC
        LEARNING_RATE_BASE_COLORS=0.000705237,  # 0.0025 * SH_C0; NASG/NASGabor and Neural use 0.00025
        LEARNING_RATE_RESIDUAL_PARAMS=0.000125,  # 0.0025 / 20; NASG/NASGabor use 0.0025 (always scaled by the training view spacing), Neural 0.008, SB 0.0025
        LEARNING_RATE_SV_SITES=0.002,  # only used with the SV appearance
        LEARNING_RATE_SV_TAUS=0.006,  # only used with the SV appearance
        LEARNING_RATE_SV_COLORS=0.0008,  # only used with the SV appearance
        LEARNING_RATE_MLP_WEIGHTS=0.003,  # only used with the Neural appearance (decayed to 0.1x over training)
        AUTO_OPACITY_LEARNING_RATE=False,  # scales the opacity learning rate within 0.025 and 0.05 based on the training view distribution
        OBSERVATION_CLOCK=Framework.ConfigParameterList(
            USE=True,  # per-primitive Adam clock: no update without gradient, per-primitive bias correction, step scaled by (1 / visibility)^gamma
            GAMMA_GEOMETRY=0.5,  # exponent for geometry and base colors (0.5 restores standard Adam's mean displacement per observation)
            GAMMA_APPEARANCE=0.0,  # exponent for the view-dependent appearance groups (0 keeps rarely observed primitives close to view-independent)
            MIN_VISIBILITY=0.015625,  # lower clamp of the visibility estimate (1/64), bounds the step multiplier
            VISIBILITY_EMA_DECAY=0.99,  # decay of the exponential moving average estimating each primitive's visibility
            UNOBSERVED_RELOCATION_ITERATIONS=200,  # relocates and prunes primitives without an update for this many iterations (0 = off), as the clock stops the regularizers from fading them
        ),
        APPEARANCE_COSINE_DECAY=Framework.ConfigParameterList(
            USE=False,  # cosine-decays the base color + residual param lrs (SV instead: sites + temperatures, all colors constant like its reference)
            START_ITERATION=7_000,  # decay start; SV reference: 1000
            MAX_STEPS=37_000,  # decay end, zero lr after; NASG/NASGabor reference: full iteration count (~13% of the initial lr left at 30k), SV reference: NUM_ITERATIONS - 3000 (freezing the geometry there too)
            FINAL_FACTOR=0.0,  # fraction of the initial lr reached at MAX_STEPS; SV reference: 0.1
            WARMUP_FACTOR=1.0,  # fraction of the initial lr before START_ITERATION (0 = frozen warmup); SV reference: 0
        ),
    ),
)
class FEVER4DTrainer(GuiTrainer):
    """Defines the trainer for the FEVER4D variant."""

    def __init__(self, **kwargs) -> None:
        self.requires_empty_cache = True
        if not Framework.config.TRAINING.GUI.ACTIVATE:
            if enable_expandable_segments():
                self.requires_empty_cache = False
                Logger.log_info('using "expandable_segments:True" with the torch cuda memory allocator')
        super().__init__(**kwargs)
        if self.DENSIFICATION_MODE not in ('adc', 'mcmc', 'confidence'):
            raise Framework.TrainingError(f'DENSIFICATION_MODE must be one of adc/mcmc/confidence, got {self.DENSIFICATION_MODE}')
        if self.LOSS.LAMBDA_COLOR_VARIANCE > 0.0 and self.renderer.RENDER_MODE not in (0, 3, 4):
            raise Framework.TrainingError(f'LAMBDA_COLOR_VARIANCE requires RENDER_MODE 0, 3, or 4, got {self.renderer.RENDER_MODE}')
        if self.LOSS.LAMBDA_DISTORTION > 0.0 and self.renderer.RENDER_MODE not in (3, 4):
            raise Framework.TrainingError(f'LAMBDA_DISTORTION requires RENDER_MODE 3 or 4, got {self.renderer.RENDER_MODE}')
        self.train_sampler = None
        self.train_loader = None
        self.loss = None
        self.train_camera_positions = None

    @pre_training_callback(priority=50)
    @torch.no_grad()
    def create_sampler(self, _, dataset: 'BaseDataset') -> None:
        """Creates the sampler and the batch iterator, a torch dataloader unless the data is preloaded."""
        if self.BATCH_SAMPLING_MODE == 'random':
            self.train_sampler = DatasetSampler(dataset=dataset.train(), random=True)
        else:
            self.train_sampler = TemporalDatasetSampler(dataset=dataset.train(), batch_size=self.BATCH_SIZE, mode=self.BATCH_SAMPLING_MODE)
        if self.DATA.PRELOADING_LEVEL == 0:
            self.train_loader = get_torch_dataloader(list(dataset.train()), self.train_sampler, self.DATA.FIELDS, self.BATCH_SIZE)
        else:
            self.train_loader = get_batch_iterator(self.train_sampler, dataset, self.BATCH_SIZE)

    @pre_training_callback(priority=40)
    @torch.no_grad()
    def setup_model(self, _, dataset: 'BaseDataset') -> None:
        """Sets up the model."""
        dataset.train()
        camera_centers = torch.unique(torch.stack([view.position for view in dataset]), dim=0)
        radius = (1.1 * torch.max(torch.linalg.norm(camera_centers - torch.mean(camera_centers, dim=0), dim=1))).item()
        Logger.log_info(f'training cameras extent: {radius:.2f}')

        time_range = getattr(dataset, 'time_range_in_seconds', (0.0, 1.0))
        fps = getattr(dataset, 'frames_per_second', len(dataset))
        Logger.log_info(f'training temporal extent: {time_range[0]:.2f} to {time_range[1]:.2f} ({fps:.1f} Hz)')

        static_scales, initial_scale_multiplier, initial_opacity = None, 1.0, 0.1
        if self.DENSIFICATION_MODE == 'mcmc':
            initial_scale_multiplier, initial_opacity = 0.1, 0.5
        point_cloud = None if self.INITIALIZATION.IGNORE_DATASET else dataset.point_cloud
        if self.INITIALIZATION.USE_DENSE and not isinstance(point_cloud, TemporalPointCloud):
            point_cloud, static_distances = compute_dense_4d_point_cloud(dataset, point_cloud, load_in_workers=self.DATA.PRELOADING_LEVEL == 0)
            static_scales = static_distances * 0.0005
            if self.DENSIFICATION_MODE != 'adc' and (n_dynamic := sum(keyframe.n_points for keyframe in point_cloud.keyframes)) < self.MAX_PRIMITIVES < n_dynamic + point_cloud.static.n_points:
                # the initialization must not exceed the primitive cap: a random subset of the static points is kept, their scales grow by sqrt(n_static / n_kept)
                # TODO: revisit, the dynamic points alone might use up the whole budget at some point (then they need subsampling too)
                static = point_cloud.static
                keep = torch.randperm(static.n_points, device=static.positions.device)[:self.MAX_PRIMITIVES - n_dynamic]
                point_cloud.static = BasicPointCloud(static.positions[keep], static.colors[keep])
                static_scales = static_scales[keep.to(static_scales.device)] * (static.n_points / keep.shape[0]) ** 0.5
                Logger.log_info(f'kept {keep.shape[0]:,} of {static.n_points:,} static points to stay within the primitive cap')
        elif point_cloud is None:
            samples = torch.rand((self.INITIALIZATION.N_RANDOM_POINTS, 3), dtype=torch.float32, device=Framework.config.GLOBAL.DEFAULT_DEVICE)
            positions = samples * dataset.bounding_box.size + dataset.bounding_box.min
            if self.INITIALIZATION.ENABLE_CARVING:
                positions = carve(positions, dataset, self.INITIALIZATION.CARVING_IN_ALL_FRUSTUMS, self.INITIALIZATION.CARVING_ENFORCE_ALPHA)
            point_cloud = BasicPointCloud(positions)
        point_cloud = EllipsoidalPointCloud4D.from_temporal(point_cloud, static_scales, initial_scale_multiplier, initial_opacity)

        if self.OPTIMIZER.AUTO_OPACITY_LEARNING_RATE:
            # scenes with training views further apart get a larger opacity learning rate
            n_neighbors = max(1, min(3, camera_centers.shape[0] - 1))
            mean_knn_distance = compute_knn_distances(camera_centers, n_neighbors=n_neighbors).mean().item()
            distance_ratio = 0.3536 / mean_knn_distance
            self.OPTIMIZER.LEARNING_RATE_OPACITIES = min(max(0.025 * distance_ratio ** -0.6, 0.025), 0.05)
            Logger.log_info(f'auto opacity lr from mean camera distance {mean_knn_distance:.4f}: {self.OPTIMIZER.LEARNING_RATE_OPACITIES:.3e}')
        self.model.primitives.appearance.auto_scale_learning_rates(self.OPTIMIZER, camera_centers)  # no-op for anything but NASG/NASGabor

        self.model.primitives.initialize_from_point_cloud(point_cloud, time_range, fps)
        self.model.primitives.training_setup(self, radius)
        if self.DENSIFICATION_MODE == 'adc':
            self.model.primitives.reset_densification_info()
        elif self.DENSIFICATION_MODE == 'confidence':
            self.model.primitives.reset_relocation_scores()
            self.model.primitives.reset_densification_info(use_abs_grad=True)
            self.model.primitives.reset_structural_errors()
        if self.USE_3D_FILTER:
            self.model.primitives.setup_3d_filter(dataset)
        if self.model.ppisp is not None:
            self.model.ppisp.initialize(dataset, self.NUM_ITERATIONS)
        # enable the in-kernel distortion output only when the loss actually uses it
        self.model.primitives.distortion_s_scale = self.LOSS.DISTORTION_S_SCALE if self.LOSS.LAMBDA_DISTORTION > 0.0 else 0.0
        self.model.primitives.distortion_normalize = self.LOSS.DISTORTION_NORMALIZE
        self.loss = FEVER4DLoss(loss_config=self.LOSS, model=self.model)
        self.train_camera_positions = camera_centers

    @training_callback(priority=120, start_iteration='LOSS.REGULARIZATION_END_ITERATION', end_iteration='LOSS.REGULARIZATION_END_ITERATION')
    @torch.no_grad()
    def disable_regularization(self, *_) -> None:
        """Disable opacity and scale regularization after confidence-aware densification."""
        if self.DENSIFICATION_MODE == 'confidence':
            self.loss.update_loss_weight('OPACITY_REGULARIZATION', 0.0)
            self.loss.update_loss_weight('SCALE_REGULARIZATION', 0.0)

    @training_callback(priority=110, start_iteration=1000, iteration_stride=1000)
    @torch.no_grad()
    def increase_appearance_degree(self, *_) -> None:
        """Increase the used appearance degree up to the maximum."""
        self.model.primitives.increase_appearance_degree()

    @training_callback(priority=100, start_iteration='DENSIFICATION_START_ITERATION', end_iteration='DENSIFICATION_END_ITERATION', iteration_stride='DENSIFICATION_INTERVAL')
    @torch.no_grad()
    def densify(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Apply densification."""
        if self.DENSIFICATION_MODE == 'mcmc':
            self.model.primitives.mcmc_densification(
                min_opacity=self.DENSIFICATION_MIN_OPACITY,
                cap_max=self.MAX_PRIMITIVES,
                camera_centers=self.train_camera_positions,
                min_camera_distance=dataset.default_camera.near_plane,
                long_axis_split=self.LONG_AXIS_SPLIT,
            )
        elif self.DENSIFICATION_MODE == 'confidence':
            self.model.primitives.confidence_densification(
                min_opacity=self.DENSIFICATION_MIN_OPACITY,
                cap_max=self.MAX_PRIMITIVES,
                iteration=iteration,
                relocate=(iteration - self.DENSIFICATION_START_ITERATION) % self.CONFIDENCE.RELOCATION_INTERVAL == 0,
                camera_centers=self.train_camera_positions,
                min_camera_distance=dataset.default_camera.near_plane,
                long_axis_split=self.LONG_AXIS_SPLIT,
                relocate_huge_faint=self.CONFIDENCE.RELOCATE_HUGE_FAINT_PRIMITIVES,
            )
        else:
            self.model.primitives.adaptive_density_control(self.ADC.GRAD_THRESHOLD, self.DENSIFICATION_MIN_OPACITY, iteration > self.ADC.OPACITY_RESET_INTERVAL, self.LONG_AXIS_SPLIT)
            if iteration < self.DENSIFICATION_END_ITERATION:
                self.model.primitives.reset_densification_info()
        if self.requires_empty_cache:
            torch.cuda.empty_cache()
        if self.USE_3D_FILTER:
            self.model.primitives.compute_3d_filter(dataset.train())

    @training_callback(priority=99, end_iteration='MORTON_ORDERING_END_ITERATION', iteration_stride='MORTON_ORDERING_INTERVAL')
    @torch.no_grad()
    def morton_ordering(self, *_) -> None:
        """Apply morton ordering to all primitive parameters and their optimizer states."""
        self.model.primitives.apply_morton_ordering()

    @training_callback(active='USE_3D_FILTER', priority=95, start_iteration='DENSIFICATION_END_ITERATION', iteration_stride=100)
    @torch.no_grad()
    def recompute_3d_filter(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Recompute 3D filter."""
        if self.DENSIFICATION_END_ITERATION < iteration < self.NUM_ITERATIONS - 100:
            self.model.primitives.compute_3d_filter(dataset.train())

    @training_callback(priority=90, start_iteration='ADC.OPACITY_RESET_INTERVAL', end_iteration='DENSIFICATION_END_ITERATION', iteration_stride='ADC.OPACITY_RESET_INTERVAL')
    @torch.no_grad()
    def reset_opacities(self, *_) -> None:
        """Reset opacities."""
        if self.DENSIFICATION_MODE == 'adc':
            self.model.primitives.reset_opacities()

    @training_callback(priority=90, start_iteration='ADC.EXTRA_OPACITY_RESET_ITERATION', end_iteration='ADC.EXTRA_OPACITY_RESET_ITERATION')
    @torch.no_grad()
    def reset_opacities_extra(self, _, dataset: 'BaseDataset') -> None:
        """Reset opacities one additional time when using a white background."""
        # original implementation only supports black or white background, this is an attempt to make it work with any color
        if self.DENSIFICATION_MODE == 'adc' and dataset.default_camera.background_color.sum() != 0.0:
            Logger.log_info('resetting opacities one additional time because using non-black background')
            self.model.primitives.reset_opacities()

    @training_callback(priority=80)
    def training_iteration(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Performs a training step."""
        # init modes
        self.model.train()
        dataset.train()
        self.loss.train()
        # update learning rate
        self.model.primitives.update_learning_rate(iteration + 1)

        # confidence-aware densification: statistics while densifying, color initialization until the last relocated primitives expire
        confidence_densification = self.DENSIFICATION_MODE == 'confidence'
        densifying = iteration < self.DENSIFICATION_END_ITERATION
        initializing_colors = confidence_densification and iteration <= self.DENSIFICATION_END_ITERATION + self.CONFIDENCE.COLOR_INITIALIZATION_ITERATIONS
        update_densification_info = (self.DENSIFICATION_MODE == 'adc' and densifying) or initializing_colors
        new_densification_info = torch.zeros_like(self.model.primitives.densification_info) if update_densification_info else None
        color_init_candidates = self.model.primitives.color_init_candidates() if initializing_colors else None

        for view in next(self.train_loader):
            # render
            bg_color = torch.rand_like(view.camera.background_color) if self.USE_RANDOM_BACKGROUND_COLOR else view.camera.background_color
            structural_error_map = torch.zeros((view.camera.height, view.camera.width), dtype=torch.float32, device='cuda') if confidence_densification and densifying else None
            image, alpha, distortion, confidence, color_variance, densification_info_single = self.renderer.render_image_training(
                view=view,
                update_densification_info=update_densification_info,
                bg_color=bg_color,
                structural_error_map=structural_error_map,
                render_color_variance=self.LOSS.LAMBDA_COLOR_VARIANCE > 0.0 and iteration >= self.LOSS.COLOR_VARIANCE_START_ITERATION,
            )
            # calculate loss
            # compose gt with background color if needed  # FIXME: integrate into data model
            rgb_gt = view.rgb
            if (alpha_gt := view.alpha) is not None:
                rgb_gt = apply_background_color(rgb_gt, alpha_gt, bg_color)
            loss = self.loss(image, rgb_gt, alpha, distortion, confidence=confidence if iteration >= 500 else None, structural_error_map=structural_error_map, color_variance=color_variance) / self.BATCH_SIZE  # confidence weighting from 500 on
            # backward
            loss.backward()
            if initializing_colors:
                self.model.primitives.initialize_colors(view, rgb_gt, iteration, color_init_candidates, densification_info_single[0, color_init_candidates] > 0.0, self.CONFIDENCE.COLOR_INITIALIZATION_ITERATIONS)
            if new_densification_info is not None:
                new_densification_info += densification_info_single

        if new_densification_info is not None:
            batch_visibility_mask = new_densification_info[0] > 0
            new_densification_info[1:, batch_visibility_mask] *= self.BATCH_SIZE / new_densification_info[0, batch_visibility_mask]
            new_densification_info[0].clamp_max_(1.0)
            self.model.primitives._densification_info += new_densification_info

        # optimizer step
        self.model.primitives.optimizer_step()
        self.model.primitives.post_optimizer_step(inject_noise=self.DENSIFICATION_MODE == 'mcmc' and self.MCMC.ADD_NOISE, apply_temporal_filter=self.USE_TEMPORAL_FILTER)
        if self.model.background_model is not None:
            self.model.background_model.step()
        if self.model.ppisp is not None:
            self.model.ppisp.step()

    @training_callback(active='WANDB.ACTIVATE', priority=10, iteration_stride='WANDB.INTERVAL')
    @torch.no_grad()
    def log_wandb(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Adds primitive count to default Weights & Biases logging."""
        Framework.wandb.log({
            '#primitives': self.model.primitives.spatial_means.shape[0]
        }, step=iteration)
        # default logging
        super().log_wandb(iteration, dataset)

    @post_training_callback(priority=1000)
    @torch.no_grad()
    def finalize(self, _, dataset: 'BaseDataset') -> None:
        """Clean up after training."""
        n_primitives = self.model.primitives.training_cleanup(
            camera_centers=self.train_camera_positions,
            min_camera_distance=dataset.default_camera.near_plane,
        )
        Logger.log_info(f'final number of primitives: {n_primitives:,}')
        with open(str(self.output_directory / 'n_primitives.txt'), 'w') as n_primitives_file:
            n_primitives_file.write(
                f'Final number of primitives: {n_primitives:,}\n\n'
                f'N_primitives:{n_primitives}'
            )
        if self.model.ppisp is not None and self.model.ppisp.config.controller_distillation:
            with torch.enable_grad():
                self.model.train()
                dataset.train()
                self.loss.train()
                self.loss.update_loss_weight('OPACITY_REGULARIZATION', 0.0)
                self.loss.update_loss_weight('SCALE_REGULARIZATION', 0.0)
                views = (view for batch in self.train_loader for view in batch)
                for _ in Logger.log_progress(range(self.model.ppisp.config.controller_training_steps), desc='distilling PPISP controller'):
                    # get random view
                    view = next(views)
                    # render
                    image = self.renderer.ppisp_controller_distillation(view=view)
                    # calculate loss
                    # compose gt with background color if needed  # FIXME: integrate into data model
                    rgb_gt = view.rgb
                    if (alpha_gt := view.alpha) is not None:
                        rgb_gt = apply_background_color(rgb_gt, alpha_gt, view.camera.background_color)
                    loss = self.loss(image, rgb_gt)
                    # backward
                    loss.backward()
                    # optimizer step
                    self.model.ppisp.step()
        if self.model.ppisp is not None and self.FIT_UNSEEN_CAMERA_PPISP and self.model.ppisp.add_cameras(dataset.test(), 5_000):
            Logger.log_warning(
                'fitting PPISP to the test cameras not seen during training with the scene frozen:\n'
                '\t-> test metrics measure actual reconstruction quality independent of camera settings\n'
                '\t-> comparisons (e.g., in papers) are only fair if baselines are evaluated the same way'
            )
            with torch.enable_grad():
                self.model.train()
                self.loss.train()
                self.loss.update_loss_weight('OPACITY_REGULARIZATION', 0.0)
                self.loss.update_loss_weight('SCALE_REGULARIZATION', 0.0)
                self.loss.update_loss_weight('PPISP_REGULARIZATION', 0.0)  # explicitly added below isolating new params
                test_sampler = DatasetSampler(dataset=dataset.test(), random=True)
                if self.DATA.PRELOADING_LEVEL == 0:
                    test_loader = get_torch_dataloader(list(dataset.test()), test_sampler, ['rgb', 'alpha'], 1)
                else:
                    test_loader = get_batch_iterator(test_sampler, dataset, 1)
                for _ in Logger.log_progress(range(5_000), desc='fitting PPISP parameters of unseen cameras'):
                    # get random view
                    view = next(test_loader)[0]
                    # render
                    image = self.renderer.ppisp_controller_distillation(view=view)
                    # calculate loss
                    # compose gt with background color if needed  # FIXME: integrate into data model
                    rgb_gt = view.rgb
                    if (alpha_gt := view.alpha) is not None:
                        rgb_gt = apply_background_color(rgb_gt, alpha_gt, view.camera.background_color)
                    loss = self.loss(image, rgb_gt) + self.model.ppisp.get_regularization_loss_unseen()
                    # backward
                    loss.backward()
                    # optimizer step
                    self.model.ppisp.step()
        if self.model.ppisp is not None:
            self.model.ppisp.create_report(self.output_directory)
