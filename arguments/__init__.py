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

from argparse import ArgumentParser, Namespace
import os
import sys


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            default_val = None if fill_none else value

            if t is bool:
                flags = ["--" + key, "-" + key[:1]] if shorthand else ["--" + key]
                group.add_argument(*flags, default=default_val, action="store_true")
                if value is True or fill_none:
                    group.add_argument(
                        "--disable_" + key, dest=key, action="store_false", default=default_val
                    )
            else:
                flags = ["--" + key, "-" + key[:1]] if shorthand else ["--" + key]
                group.add_argument(*flags, default=default_val, type=t)

    def extract(self, args):
        group = GroupParams()
        for k, v in vars(args).items():
            if k in vars(self) or ("_" + k) in vars(self):
                setattr(group, k, v)
        return group


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.device = "cuda:0"
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self.enhanced_dir = "enhance"
        self.max_enhanced = -1
        self.other_scene_dir = ""
        self._resolution = 1
        self._white_background = False
        self.data_device = "cpu"
        self.eval = False
        self.scene_name = "scene"
        self.image_buffer_size = 10

        # FastGS rasterizer & Compact-Box multiplier (must match between train and render)
        self.use_fastgs = True
        self.mult = 0.6

        # VSNF hyperparameters
        self.use_vsnf = True
        self.use_learned_bg = True
        self.loo_routing = True
        self.latent_dim = 32
        self.feature_dim = 32
        self.embed_dim = 32
        self.pos_multires = 6
        self.mlp_hidden_dim = 64
        self.encoder_input_size = 256
        self.queue_size = 50
        self.contra_temp = 0.07
        self.gen_batch_size = 32

        # PGSO hyperparameters (Appendix C & D)
        self.use_pgso = True
        self.pgso_sigma_max = 2.0
        self.pgso_beta = 1.0
        self.pgso_lambda_c = 1e-4
        self.pgso_ema_decay = 0.95
        self.pgso_conflict_gamma = 2.0
        self.pgso_eps_g = 1e-8
        self.pgso_prune_omega = 0.15
        self.pgso_use_gate = True
        self.pgso_use_target = True
        self.pgso_use_bound = True

        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        # FastGS 30k reference defaults; step counts left at -1 scale proportionally with --iterations
        self.iterations = 30_000
        self.position_lr_init = 1.6e-4
        self.position_lr_final = 1.6e-6
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = -1
        self.feature_lr = 0.0025
        self.lowfeature_lr = 0.0025
        self.highfeature_lr = 0.005
        self.opacity_lr = 0.025
        self.opacity_eta_lr = 0.01
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001

        # VSNF learning rates
        self.embed_lr = 0.0025
        self.uv_coord_lr = 5e-3
        self.appearance_ae_lr = 1e-3
        self.appearance_gen_lr = 1e-3
        self.modulator_mlp_lr = 1e-3

        # Loss weights & warm-up (-1 scales proportionally from 30k reference)
        self.lambda_dssim = 0.2
        self.lambda_contra = 0.1
        self.lambda_dvar = 0.10
        self.orig_sample_prob = 0.5
        self.enh_geo_grad_scale = 0.35
        self.fastgs_orig_score_prob = 0.75
        self.pgso_warmup_iter = -1
        self.sh_up_interval = -1

        # FastGS multi-view consistent densification & pruning (arXiv:2511.04283, outdoor/underwater)
        self.percent_dense = 0.002
        self.dense = 0.002
        self.loss_thresh = 0.08
        self.grad_thresh = 0.0002
        self.grad_abs_thresh = 0.0010
        self.fastgs_num_score_views = 10
        self.fastgs_final_prune_min_opacity = 0.02

        # Schedule (-1 auto-scales from FastGS 30k reference by iterations / 30_000)
        self.densify_from_iter = -1
        self.densify_until_iter = -1
        self.densification_interval = -1
        self.densify_grad_threshold = 0.0002
        self.opacity_threshold = 0.005
        self.use_por = False
        self.opacity_reset_interval = -1
        self.random_background = False

        super().__init__(parser, "Optimization Parameters")


def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print(f"Config file found: {cfgfilepath}")
            cfgfile_string = cfg_file.read()
    except (TypeError, FileNotFoundError):
        print("Config file not found; using command-line arguments.")

    args_cfgfile = eval(cfgfile_string)
    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v is not None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
