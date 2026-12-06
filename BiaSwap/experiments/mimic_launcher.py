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
            display_freq=1600, print_freq=480,
        )

        return [
            opt.specify(
                name="mimic_5pct_v_age"
            ),
        ]

    def train_options(self):
        common_options = self.options()
        return [opt.specify(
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
                preprocess="scale_width",  # For testing, scale but don't crop
                load_size=256, crop_size=256,
                evaluation_metrics="structure_style_grid_generation"
            ),
        ]
