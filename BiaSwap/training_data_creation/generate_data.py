from collect_data import mimic
from torch.utils.data import DataLoader

for each in [0.01, 0.02, 0.05, 0.005, 1.0]:
    print(f":::::::::::Bias Ratio {each}:::::::::::")
    all_dt_mimic = mimic(bias_conflict_ratio=each)

    train = all_dt_mimic["train"]
    val = all_dt_mimic["val"]
    test = all_dt_mimic["test"]

    train_dl = DataLoader(
                train,
                batch_size=64,
                shuffle=False,
                num_workers=1
            )
    val_dl = DataLoader(
                val,
                batch_size=64,
                shuffle=False,
                num_workers=1
            )
    test_dl = DataLoader(
                test,
                batch_size=64,
                shuffle=False,
                num_workers=1
            )

    for batch_idx, (images, main_lbl, color_lbl, main_grp, color_grp) in enumerate(train_dl):
        print(batch_idx)

    for batch_idx, (images, main_lbl, color_lbl, main_grp, color_grp) in enumerate(val_dl):
        print(batch_idx)

    for batch_idx, (images, main_lbl, color_lbl, main_grp, color_grp) in enumerate(test_dl):
        print(batch_idx)