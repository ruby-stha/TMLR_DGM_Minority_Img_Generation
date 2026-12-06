from .tmux_launcher import Options, TmuxLauncher


class Launcher(TmuxLauncher):
    def options(self):
        opt = Options()
        opt.set(
            dataroot="/home/all_data/mimic_biaswap_256/v_age/0.05/files/preproc_256x256/train/align",
            dataset_mode="imagefolder",name="mimic_5pct_v_age",
            checkpoints_dir="./checkpoints_mimic/",
            num_gpus=4, batch_size=16,
            # scale the image such that the short side is |load_size|, and
            # crop a square window of |crop_size|.
            preprocess="resize",
            load_size=256, crop_size=256,
        )

        return [
            opt.specify(
                name="mimic_5pct_v_age"
            ),
        ]

    def train_options(self):
        common_options = self.options()
        return [opt.specify(
            display_freq=1600, print_freq=480,
            continue_train=True,
            evaluation_metrics="none") for opt in common_options]
        
    def test_options(self):
        opt = self.options()[0]
        return [
            # Swapping Grid Visualization. Fig 12 of the arxiv paper
            opt.tag("swapping_grid").specify(
                num_gpus=1,
                batch_size=1,
                dataroot="/home/all_data/mimic_biaswap_256/files/preproc_256x256/val",
                dataset_mode="imagefolder",
                preprocess="resize",  # For testing, scale but don't crop
                load_size=256, crop_size=256,
                evaluation_metrics="structure_style_grid_generation"
            ),
            
            # Simple Swapping code for quick testing
            opt.tag("simple_swapping").specify(
                num_gpus=1,
                batch_size=1,
                dataroot="",  # dataroot is ignored.
                result_dir="./results/",
                preprocess="resize",
                load_size=256,
                evaluation_metrics="simple_swapping",
                # Specify the two images here.
                input_structure_image="",
                input_texture_image="",
                texture_mix_alpha=1.0,
            ),
            
            # Simple interpolation images for quick testing
            opt.tag("simple_interpolation").specify(
                num_gpus=1,
                batch_size=1,
                dataroot="",  # dataroot is ignored.
                result_dir="./results/",
                preprocess="scale_shortside",
                load_size=512,
                evaluation_metrics="simple_swapping",
                # Specify the two images here.
                input_structure_image=".",
                input_texture_image=".",
                texture_mix_alpha='0.0 0.25 0.5 0.75 1.0',
            )
        ]
