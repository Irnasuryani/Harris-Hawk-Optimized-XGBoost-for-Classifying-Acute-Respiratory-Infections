X_full = X.copy()
y_fit = y.copy()

print(f"\nShape data awal : {X_full.shape}")
# preprocess_fold_mice mengembalikan:
# X_train_processed, X_test_processed

X_full_proc, _ = preprocess_fold_mice(
    X_full,
    X_full.copy(),
    numerical_cols,
    categorical_cols
)

print(f"Shape setelah MICE : {X_full_proc.shape}")
X_full_res, y_full_res = smotenc_balancing(
    X_full_proc,
    y_fit,
    categorical_cols,
    config
)

print(f"Shape setelah SMOTE : {X_full_res.shape}")
print(f"Jumlah kelas 0 : {(y_full_res==0).sum()}")
print(f"Jumlah kelas 1 : {(y_full_res==1).sum()}")
print("\n[D] Training Final XGBoost")

final_model = train_xgboost_model(
    X_full_res,
    y_full_res,
    best_params
)

print("Training selesai.")
print("\n" + "="*70)
print("SHAP ANALYSIS")
print("="*70)

explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_full_proc)

print("\n[1] SHAP Summary Plot")

plt.figure(figsize=(10,8))

shap.summary_plot(
    shap_values,
    X_full_proc,
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\n[2] SHAP Feature Importance")

plt.figure(figsize=(10,8))

shap.summary_plot(
    shap_values,
    X_full_proc,
    plot_type="bar",
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_bar_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\n[3] Ranking Feature Importance")

mean_abs_shap = np.abs(shap_values).mean(axis=0)

shap_importance = (
    pd.DataFrame({
        "Fitur": X_full_proc.columns,
        "Mean_SHAP_Importance": mean_abs_shap
    })
    .sort_values(
        by="Mean_SHAP_Importance",
        ascending=False
    )
    .reset_index(drop=True)
)

print(shap_importance)

print("\n[4] SHAP Dependence Plot")

top_features = shap_importance["Fitur"].head(3)

for feat in top_features:

    shap.dependence_plot(
        feat,
        shap_values,
        X_full_proc,
        show=False
    )

    plt.title(f"Dependence Plot - {feat}")

    plt.tight_layout()

    plt.savefig(
        f"shap_dependence_{feat}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

print("\nDependence plot selesai.")

print("\n[5] SHAP Force Plot")

shap.initjs()

force_plot = shap.force_plot(
    explainer.expected_value,
    shap_values[0],
    X_full_proc.iloc[0]
)
print("\n[6] SHAP Waterfall Plot")

shap.plots._waterfall.waterfall_legacy(
    explainer.expected_value,
    shap_values[0],
    feature_names=X_full_proc.columns
)

print("\nSHAP Analysis selesai.")
