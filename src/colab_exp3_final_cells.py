"""Notebook cells for the full shared-split CNN run."""


def final_cells(markdown, code):
    return [
        markdown(
            "## 7. Final run settings\n\n"
            "The T4 benchmark reached about 1,050 training images/second by epoch 3, "
            "with validation MAE still improving. Use all 264,343 train, 63,378 validation, "
            "and 52,390 test galaxies. Keep 128×128 RGB, batch size 64, and the benchmark "
            "CNN/AdamW settings. Train up to 15 epochs; select by validation MAE with "
            "patience 4 and reduce the learning rate when validation stalls. Estimated "
            "training time is roughly 1–1.5 hours after image staging; actual Colab timing varies.\n\n"
            "The test images are staged but never used during fitting or selection. Score the "
            "held-out test split once after the best validation checkpoint has been saved."
        ),
        markdown(
            "## 8. Stage all images for the shared split\n\n"
            "This scans the archive and extracts every catalogue cutout to the temporary VM disk. "
            "It checks that every split row has a matching image before training."
        ),
        code(
            r"""
full_rows = catalogue.copy()
if full_rows[TARGET].isna().any():
    raise ValueError("The target contains missing values")
full_rows["image_name"] = full_rows.apply(image_filename, axis=1)
if full_rows["image_name"].duplicated().any():
    raise ValueError("Generated image names are not unique")

all_names = set(full_rows["image_name"])
already_present = {path.name for path in image_dir.glob("*.jpg")}
remaining_names = all_names - already_present
found_names = set()
with tarfile.open(archive_path, mode="r:*") as tar:
    for member in tqdm(tar, desc="Staging all split cutouts"):
        basename = Path(member.name).name
        if basename not in remaining_names or not member.isfile():
            continue
        source = tar.extractfile(member)
        if source is None:
            continue
        with source, open(image_dir / basename, "wb") as output:
            shutil.copyfileobj(source, output)
        found_names.add(basename)

missing_names = all_names - already_present - found_names
if missing_names:
    raise FileNotFoundError(
        f"Found {len(all_names) - len(missing_names):,}/{len(all_names):,} cutouts. "
        f"Examples missing: {list(missing_names)[:5]}"
    )

expected_counts = {"train": 264343, "validation": 63378, "test": 52390}
counts = full_rows.groupby("split").size().to_dict()
if counts != expected_counts:
    raise ValueError(f"Unexpected split counts: {counts}")
print("All catalogue images found. Counts:")
print(full_rows.groupby("split").agg(galaxies=("image_name", "size"), tiles=("tile_index", "nunique")))
print("Extracted image GB:", round(sum(p.stat().st_size for p in image_dir.glob("*.jpg")) / 1e9, 2))
"""
        ),
        markdown(
            "## 9. Train on all training galaxies and select by validation\n\n"
            "This starts a fresh model. It saves the best validation-MAE checkpoint and stops "
            "after four epochs without improvement, up to 15 epochs. Do not run test scoring "
            "until this cell completes."
        ),
        code(
            r"""
MAX_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 4
FINAL_BATCH_SIZE = 64
train_rows = full_rows.loc[full_rows["split"].eq("train")].reset_index(drop=True)
valid_rows = full_rows.loc[full_rows["split"].eq("validation")].reset_index(drop=True)
test_rows = full_rows.loc[full_rows["split"].eq("test")].reset_index(drop=True)
train_loader = DataLoader(
    GalaxyCutoutDataset(train_rows), batch_size=FINAL_BATCH_SIZE, shuffle=True,
    num_workers=2, pin_memory=True, persistent_workers=True,
)
valid_loader = DataLoader(
    GalaxyCutoutDataset(valid_rows), batch_size=FINAL_BATCH_SIZE, shuffle=False,
    num_workers=2, pin_memory=True, persistent_workers=True,
)

model = SmallGalaxyCNN().to("cuda")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_function = nn.MSELoss()
scaler = torch.amp.GradScaler("cuda", enabled=True)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
)

def final_epoch(loader, training):
    model.train(training)
    losses, y_true, y_pred = [], [], []
    start = time.perf_counter()
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, targets in tqdm(loader, leave=False):
            images = images.to("cuda", non_blocking=True)
            targets = targets.to("cuda", non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(images)
                loss = loss_function(outputs, targets)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            losses.append(float(loss.detach().cpu()))
            y_true.extend(targets.detach().cpu().numpy())
            y_pred.extend(outputs.detach().cpu().numpy())
    seconds = time.perf_counter() - start
    return {
        "loss": float(np.mean(losses)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "seconds": seconds,
        "images_per_second": len(loader.dataset) / seconds,
    }

final_history = []
best_mae = float("inf")
stale_epochs = 0
best_checkpoint_path = CHECKPOINT_DIR / "cnn_final_best.pt"
for epoch in range(1, MAX_EPOCHS + 1):
    train_metrics = final_epoch(train_loader, training=True)
    validation_metrics = final_epoch(valid_loader, training=False)
    scheduler.step(validation_metrics["mae"])
    record = {
        "epoch": epoch,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "train": train_metrics,
        "validation": validation_metrics,
    }
    final_history.append(record)
    if validation_metrics["mae"] < best_mae:
        best_mae = validation_metrics["mae"]
        stale_epochs = 0
        torch.save(
            {"epoch": epoch, "model_state": model.state_dict(), "history": final_history},
            best_checkpoint_path,
        )
    else:
        stale_epochs += 1
    print(json.dumps(record, indent=2))
    if stale_epochs >= EARLY_STOPPING_PATIENCE:
        print(f"Early stopping at epoch {epoch}; best validation MAE={best_mae:.5f}")
        break

history_path = CHECKPOINT_DIR / "cnn_final_training_history.json"
history_path.write_text(json.dumps(final_history, indent=2), encoding="utf-8")
print("Best checkpoint:", best_checkpoint_path)
print("Epochs completed:", len(final_history))
"""
        ),
        markdown(
            "## 10. Score the held-out test split once\n\n"
            "Run this only after training has selected and saved its best validation checkpoint. "
            "A Drive guard prevents accidental second scoring."
        ),
        code(
            r"""
test_metrics_path = CHECKPOINT_DIR / "cnn_final_test_metrics.json"
test_predictions_path = CHECKPOINT_DIR / "cnn_final_test_predictions.csv"
if test_metrics_path.exists() or test_predictions_path.exists():
    raise FileExistsError("Final test outputs already exist in Drive; do not rescore the test set.")

best_checkpoint = torch.load(best_checkpoint_path, map_location="cuda", weights_only=True)
model.load_state_dict(best_checkpoint["model_state"])
test_loader = DataLoader(
    GalaxyCutoutDataset(test_rows), batch_size=FINAL_BATCH_SIZE, shuffle=False,
    num_workers=2, pin_memory=True, persistent_workers=True,
)
model.eval()
test_targets, test_predictions = [], []
test_start = time.perf_counter()
with torch.no_grad():
    for images, targets in tqdm(test_loader, desc="Final held-out test scoring"):
        images = images.to("cuda", non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            predictions = model(images)
        test_targets.extend(targets.numpy())
        test_predictions.extend(predictions.float().cpu().numpy())
test_seconds = time.perf_counter() - test_start

best_validation_mae = float(best_checkpoint["history"][-1]["validation"]["mae"])
test_metrics = {
    "split": "tile-grouped held-out test",
    "galaxies": len(test_rows),
    "tiles": int(test_rows["tile_index"].nunique()),
    "best_validation_epoch": int(best_checkpoint["epoch"]),
    "best_validation_mae": best_validation_mae,
    "mae": float(mean_absolute_error(test_targets, test_predictions)),
    "rmse": float(np.sqrt(mean_squared_error(test_targets, test_predictions))),
    "r2": float(r2_score(test_targets, test_predictions)),
    "scoring_seconds": test_seconds,
    "images_per_second": len(test_rows) / test_seconds,
    "gpu": torch.cuda.get_device_name(0),
    "image_size": IMAGE_SIZE,
    "batch_size": FINAL_BATCH_SIZE,
    "max_epochs": MAX_EPOCHS,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "target": TARGET,
}
test_metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
test_output = test_rows[["id_str", "tile_index", TARGET]].copy()
test_output["prediction"] = test_predictions
test_output.to_csv(test_predictions_path, index=False)
print(json.dumps(test_metrics, indent=2))

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].plot([row["epoch"] for row in final_history], [row["validation"]["mae"] for row in final_history], marker="o")
axes[0].set(xlabel="Epoch", ylabel="Validation MAE", title="Validation learning curve")
axes[0].grid(alpha=0.25)
hb = axes[1].hexbin(test_targets, test_predictions, gridsize=45, mincnt=1, bins="log", cmap="viridis")
axes[1].plot([0, 1], [0, 1], "--", color="white", linewidth=1)
axes[1].set(xlabel="Observed score", ylabel="Predicted score", title="Held-out test predictions", xlim=(0, 1), ylim=(0, 1))
fig.colorbar(hb, ax=axes[1], label="log10(count)")
fig.tight_layout()
figure_path = CHECKPOINT_DIR / "cnn_final_summary.png"
fig.savefig(figure_path, dpi=180, bbox_inches="tight")
plt.show()
print("Saved figure:", figure_path)
"""
        ),
    ]
