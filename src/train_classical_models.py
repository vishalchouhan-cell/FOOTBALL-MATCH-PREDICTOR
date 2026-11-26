import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import joblib
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report, confusion_matrix

from dataset_temporal import load_temporal_splits
from config import MODELS_DIR, ASSETS_DIR, RESULTS_DIR

def evaluate_predictions(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    # Target map: 0: H, 1: D, 2: A -> Draw is index 1
    draw_f1 = f1_score(y_true == 1, y_pred == 1, zero_division=0)
    loss = log_loss(y_true, y_prob) if y_prob is not None else np.nan
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "draw_f1": round(draw_f1, 4),
        "log_loss": round(loss, 4) if not np.isnan(loss) else None
    }

def run_decision_tree_experiments(X_train, y_train, X_val, y_val, X_test, y_test, assets_dir):
    print("\n" + "="*50)
    print("1. Running Decision Tree Experiments (Gini vs Entropy & Depth Tuning)")
    print("="*50)
    
    depths = range(1, 16)
    results = []
    
    best_dt = None
    best_val_f1 = -1
    best_params = {}
    
    for criterion in ["gini", "entropy"]:
        for depth in depths:
            clf = DecisionTreeClassifier(criterion=criterion, max_depth=depth, random_state=42)
            clf.fit(X_train, y_train)
            
            tr_pred = clf.predict(X_train)
            val_pred = clf.predict(X_val)
            val_prob = clf.predict_proba(X_val)
            
            tr_acc = accuracy_score(y_train, tr_pred)
            val_acc = accuracy_score(y_val, val_pred)
            val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
            
            results.append({
                "criterion": criterion,
                "depth": depth,
                "train_acc": tr_acc,
                "val_acc": val_acc,
                "val_f1": val_f1
            })
            
            # Select best based on validation Macro F1 to balance Draw predictions
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_dt = clf
                best_params = {"criterion": criterion, "max_depth": depth}
                
    df_dt_res = pd.DataFrame(results)
    
    # Plot Decision Tree Depth Sensitivity Curve
    plt.figure(figsize=(10, 5.5))
    for crit, color, style in [("gini", "#1f77b4", "-"), ("entropy", "#d62728", "--")]:
        sub = df_dt_res[df_dt_res["criterion"] == crit]
        plt.plot(sub["depth"], sub["train_acc"], color=color, linestyle=":", alpha=0.6, label=f"Train ({crit})")
        plt.plot(sub["depth"], sub["val_acc"], color=color, linestyle=style, linewidth=2, label=f"Val ({crit})")
        
    plt.axvline(best_params["max_depth"], color="green", linestyle="-.", label=f"Optimal Depth={best_params['max_depth']} ({best_params['criterion']})")
    plt.title("Decision Tree Complexity Analysis: Train vs. Validation Accuracy", fontsize=12, fontweight="bold")
    plt.xlabel("Tree Max Depth", fontsize=11, fontweight="bold")
    plt.ylabel("Accuracy", fontsize=11, fontweight="bold")
    plt.xticks(depths)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    dt_fig_path = os.path.join(assets_dir, "dt_depth_sensitivity.png")
    plt.savefig(dt_fig_path, dpi=200)
    plt.close()
    print(f"Saved DT Depth curve to {dt_fig_path}")
    
    # Evaluate best DT on test set
    test_pred = best_dt.predict(X_test)
    test_prob = best_dt.predict_proba(X_test)
    val_pred = best_dt.predict(X_val)
    val_prob = best_dt.predict_proba(X_val)
    tr_pred = best_dt.predict(X_train)
    
    eval_tr = evaluate_predictions(y_train, tr_pred)
    eval_val = evaluate_predictions(y_val, val_pred, val_prob)
    eval_te = evaluate_predictions(y_test, test_pred, test_prob)
    
    print(f"Best DT Params: {best_params}")
    print(f"  Train Acc: {eval_tr['accuracy']:.4f}")
    print(f"  Val   Acc: {eval_val['accuracy']:.4f} | Macro F1: {eval_val['macro_f1']:.4f} | Draw F1: {eval_val['draw_f1']:.4f}")
    print(f"  Test  Acc: {eval_te['accuracy']:.4f} | Macro F1: {eval_te['macro_f1']:.4f} | Draw F1: {eval_te['draw_f1']:.4f}")
    
    return best_dt, best_params, eval_tr, eval_val, eval_te

def run_svm_experiments(X_train, y_train, X_val, y_val, X_test, y_test):
    print("\n" + "="*50)
    print("2. Running Support Vector Machine Experiments (Linear vs RBF Kernel)")
    print("="*50)
    
    # 2.1 Linear SVM tuning over C
    c_values = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    best_linear_svm = None
    best_linear_f1 = -1
    best_c_linear = None
    
    for c in c_values:
        clf = SVC(kernel="linear", C=c)
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        if val_f1 > best_linear_f1:
            best_linear_f1 = val_f1
            best_linear_svm = clf
            best_c_linear = c
            
    # 2.2 RBF SVM tuning over C and gamma
    gamma_values = ["scale", "auto", 0.01, 0.05, 0.1]
    best_rbf_svm = None
    best_rbf_f1 = -1
    best_rbf_params = {}
    
    for c in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        for g in gamma_values:
            clf = SVC(kernel="rbf", C=c, gamma=g)
            clf.fit(X_train, y_train)
            val_pred = clf.predict(X_val)
            val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
            if val_f1 > best_rbf_f1:
                best_rbf_f1 = val_f1
                best_rbf_svm = clf
                best_rbf_params = {"C": c, "gamma": g}

    # Probabilities for the log-loss: Platt scaling fitted on 5-fold cross-validated SVM scores,
    # which is what SVC(probability=True) did internally (that option is deprecated in
    # scikit-learn 1.9 and removed in 1.11). Class predictions and support vectors still come
    # from the SVMs above, so the tuning and accuracies do not change.
    lin_prob_model = CalibratedClassifierCV(SVC(kernel="linear", C=best_c_linear),
                                            cv=5, ensemble=False).fit(X_train, y_train)
    rbf_prob_model = CalibratedClassifierCV(SVC(kernel="rbf", **best_rbf_params),
                                            cv=5, ensemble=False).fit(X_train, y_train)

    # Evaluate Linear SVM
    tr_pred_lin = best_linear_svm.predict(X_train)
    val_pred_lin = best_linear_svm.predict(X_val)
    val_prob_lin = lin_prob_model.predict_proba(X_val)
    te_pred_lin = best_linear_svm.predict(X_test)
    te_prob_lin = lin_prob_model.predict_proba(X_test)
    
    lin_eval_tr = evaluate_predictions(y_train, tr_pred_lin)
    lin_eval_val = evaluate_predictions(y_val, val_pred_lin, val_prob_lin)
    lin_eval_te = evaluate_predictions(y_test, te_pred_lin, te_prob_lin)
    
    print(f"Best Linear SVM (C={best_c_linear}):")
    print(f"  Total Support Vectors: {best_linear_svm.n_support_.sum()} (Per-class: {best_linear_svm.n_support_})")
    print(f"  Train Acc: {lin_eval_tr['accuracy']:.4f}")
    print(f"  Val   Acc: {lin_eval_val['accuracy']:.4f} | Macro F1: {lin_eval_val['macro_f1']:.4f} | Draw F1: {lin_eval_val['draw_f1']:.4f}")
    print(f"  Test  Acc: {lin_eval_te['accuracy']:.4f} | Macro F1: {lin_eval_te['macro_f1']:.4f} | Draw F1: {lin_eval_te['draw_f1']:.4f}")
    
    # Evaluate RBF SVM
    tr_pred_rbf = best_rbf_svm.predict(X_train)
    val_pred_rbf = best_rbf_svm.predict(X_val)
    val_prob_rbf = rbf_prob_model.predict_proba(X_val)
    te_pred_rbf = best_rbf_svm.predict(X_test)
    te_prob_rbf = rbf_prob_model.predict_proba(X_test)
    
    rbf_eval_tr = evaluate_predictions(y_train, tr_pred_rbf)
    rbf_eval_val = evaluate_predictions(y_val, val_pred_rbf, val_prob_rbf)
    rbf_eval_te = evaluate_predictions(y_test, te_pred_rbf, te_prob_rbf)
    
    print(f"\nBest RBF SVM (C={best_rbf_params['C']}, gamma={best_rbf_params['gamma']}):")
    print(f"  Total Support Vectors: {best_rbf_svm.n_support_.sum()} (Per-class: {best_rbf_svm.n_support_})")
    print(f"  Train Acc: {rbf_eval_tr['accuracy']:.4f}")
    print(f"  Val   Acc: {rbf_eval_val['accuracy']:.4f} | Macro F1: {rbf_eval_val['macro_f1']:.4f} | Draw F1: {rbf_eval_val['draw_f1']:.4f}")
    print(f"  Test  Acc: {rbf_eval_te['accuracy']:.4f} | Macro F1: {rbf_eval_te['macro_f1']:.4f} | Draw F1: {rbf_eval_te['draw_f1']:.4f}")
    
    # saved together: the SVM gives the class predictions, the calibrated copy the probabilities
    linear_models = {"svm": best_linear_svm, "probabilities": lin_prob_model}
    rbf_models = {"svm": best_rbf_svm, "probabilities": rbf_prob_model}
    return linear_models, best_c_linear, lin_eval_tr, lin_eval_val, lin_eval_te, \
           rbf_models, best_rbf_params, rbf_eval_tr, rbf_eval_val, rbf_eval_te

def run_random_forest_experiments(X_train, y_train, X_val, y_val, X_test, y_test, feature_names, assets_dir):
    print("\n" + "="*50)
    print("3. Running Random Forest Experiments (Bagging & OOB Score Analysis)")
    print("="*50)
    
    estimator_list = [25, 50, 75, 100, 150, 200, 250, 300, 400]
    rf_records = []
    
    best_rf = None
    best_val_f1 = -1
    best_n_trees = None
    
    for n_trees in estimator_list:
        clf = RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=6,
            min_samples_split=5,
            oob_score=True,
            random_state=42,
            n_jobs=4
        )
        clf.fit(X_train, y_train)
        
        tr_acc = accuracy_score(y_train, clf.predict(X_train))
        val_pred = clf.predict(X_val)
        val_acc = accuracy_score(y_val, val_pred)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        oob = clf.oob_score_
        # (no test accuracy here: the test set is scored once, for the selected forest only)

        rf_records.append({
            "n_estimators": n_trees,
            "oob_score": oob,
            "train_acc": tr_acc,
            "val_acc": val_acc,
            "val_f1": val_f1
        })
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_rf = clf
            best_n_trees = n_trees
            
    df_rf = pd.DataFrame(rf_records)
    
    # Plot OOB Error vs. Validation Accuracy Curve
    plt.figure(figsize=(10, 5))
    plt.plot(df_rf["n_estimators"], df_rf["oob_score"], marker="o", color="#2ca02c", linewidth=2.2, label="OOB Accuracy (Bootstrap Proxy)")
    plt.plot(df_rf["n_estimators"], df_rf["val_acc"], marker="s", color="#1f77b4", linewidth=2.2, label="Validation Accuracy (2023-24 Season)")
    plt.axvline(best_n_trees, color="gray", linestyle=":", label=f"Selected: {best_n_trees} trees (best validation macro F1)")
    plt.title("Random Forest: Out-of-Bag (OOB) Generalization vs. Number of Estimators", fontsize=12, fontweight="bold")
    plt.xlabel("Number of Estimators (Trees)", fontsize=11, fontweight="bold")
    plt.ylabel("Accuracy", fontsize=11, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True)
    plt.tight_layout()
    rf_curve_path = os.path.join(assets_dir, "rf_oob_convergence.png")
    plt.savefig(rf_curve_path, dpi=200)
    plt.close()
    print(f"Saved RF OOB convergence curve to {rf_curve_path}")
    
    # Feature Importances Plot (Mean Decrease in Impurity)
    importances = best_rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:15] # Top 15
    top_features = [feature_names[i] for i in sorted_idx]
    top_importances = importances[sorted_idx]
    
    plt.figure(figsize=(10, 6))
    colors = ["#d62728" if "pc" in f or "mismatch" in f or "cluster" in f else "#1f77b4" for f in top_features]
    bars = plt.barh(range(len(top_features)), top_importances[::-1], color=colors[::-1], align="center")
    plt.yticks(range(len(top_features)), top_features[::-1], fontsize=9)
    plt.xlabel("Mean Decrease in Impurity (Feature Importance)", fontsize=11, fontweight="bold")
    plt.title("Random Forest Top 15 Feature Importances (Red = Unsupervised Tactical Features)", fontsize=12, fontweight="bold")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    rf_feat_path = os.path.join(assets_dir, "rf_feature_importance.png")
    plt.savefig(rf_feat_path, dpi=200)
    plt.close()
    print(f"Saved RF Feature Importance plot to {rf_feat_path}")
    
    # Final RF Evaluation
    tr_pred = best_rf.predict(X_train)
    val_pred = best_rf.predict(X_val)
    val_prob = best_rf.predict_proba(X_val)
    te_pred = best_rf.predict(X_test)
    te_prob = best_rf.predict_proba(X_test)
    
    rf_eval_tr = evaluate_predictions(y_train, tr_pred)
    rf_eval_val = evaluate_predictions(y_val, val_pred, val_prob)
    rf_eval_te = evaluate_predictions(y_test, te_pred, te_prob)
    
    print(f"Best RF (n_estimators={best_n_trees}):")
    print(f"  OOB Score: {best_rf.oob_score_:.4f}")
    print(f"  Train Acc: {rf_eval_tr['accuracy']:.4f}")
    print(f"  Val   Acc: {rf_eval_val['accuracy']:.4f} | Macro F1: {rf_eval_val['macro_f1']:.4f} | Draw F1: {rf_eval_val['draw_f1']:.4f}")
    print(f"  Test  Acc: {rf_eval_te['accuracy']:.4f} | Macro F1: {rf_eval_te['macro_f1']:.4f} | Draw F1: {rf_eval_te['draw_f1']:.4f}")
    
    return best_rf, best_n_trees, rf_eval_tr, rf_eval_val, rf_eval_te

def run_baselines(X_train, y_train, X_val, y_val, X_test, y_test):
    """Two reference points for every course model, on the same features and splits:
    - class frequencies: always predict the most common result of the training seasons (a home
      win), with the training-season frequencies as probabilities. A model that does not beat
      this has learned nothing useful;
    - multinomial logistic regression: the simplest probabilistic classifier, with C chosen on
      validation macro F1 exactly like the other models."""
    print("\n" + "="*50)
    print("0. Baselines (class frequencies, logistic regression)")
    print("="*50)
    parts = {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}

    freq = np.bincount(y_train, minlength=3) / len(y_train)
    majority = int(np.argmax(freq))
    base_eval = {p: evaluate_predictions(y, np.full(len(y), majority), np.tile(freq, (len(y), 1)))
                 for p, (X, y) in parts.items()}

    best = None
    for c in [0.001, 0.01, 0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=c, max_iter=5000).fit(X_train, y_train)
        val_f1 = f1_score(y_val, clf.predict(X_val), average="macro", zero_division=0)
        if best is None or val_f1 > best[0]:
            best = (val_f1, c, clf)
    _, c_lr, lr = best
    lr_eval = {p: evaluate_predictions(y, lr.predict(X), lr.predict_proba(X)) for p, (X, y) in parts.items()}

    names = {0: "home win", 1: "draw", 2: "away win"}
    print(f"Class frequencies (always '{names[majority]}'): training shares "
          f"home {freq[0]:.3f}, draw {freq[1]:.3f}, away {freq[2]:.3f}")
    for label, ev in (("Class frequencies", base_eval), (f"Logistic regression (C={c_lr})", lr_eval)):
        print(f"  {label}: Train Acc {ev['train']['accuracy']:.4f} | Val Acc {ev['val']['accuracy']:.4f} | "
              f"Test Acc {ev['test']['accuracy']:.4f} | Test Macro F1 {ev['test']['macro_f1']:.4f} | "
              f"Test Log-Loss {ev['test']['log_loss']}")
    return names[majority], base_eval, c_lr, lr_eval


def plot_2d_decision_boundaries(X_train, y_train, feature_names, assets_dir):
    """
    Train Decision Tree, Linear SVM, and RBF SVM strictly on the 2D Tactical Subspace
    (delta_pc1 and delta_pc2) and plot their decision surfaces side-by-side.
    """
    print("\n" + "="*50)
    print("4. Generating 2D Decision Boundary Comparison Plot (PCA Tactical Space)")
    print("="*50)
    
    idx_pc1 = feature_names.index("delta_pc1")
    idx_pc2 = feature_names.index("delta_pc2")
    
    X2_train = X_train[:, [idx_pc1, idx_pc2]]
    
    # Fit the 3 representative models on 2D
    m_dt = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X2_train, y_train)
    m_svm_lin = SVC(kernel="linear", C=0.1, random_state=42).fit(X2_train, y_train)
    m_svm_rbf = SVC(kernel="rbf", C=1.0, gamma=0.5, random_state=42).fit(X2_train, y_train)
    
    # Create meshgrid
    x_min, x_max = X2_train[:, 0].min() - 0.5, X2_train[:, 0].max() + 0.5
    y_min, y_max = X2_train[:, 1].min() - 0.5, X2_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    
    models = [
        ("Decision Tree (Orthogonal Partitions)", m_dt),
        ("Linear SVM (Hyperplane Margin)", m_svm_lin),
        ("RBF SVM (Gaussian Non-Linear Margin)", m_svm_rbf)
    ]
    
    cmap_bg = matplotlib.colormaps["coolwarm"].resampled(3)  # plt.cm.get_cmap was removed in matplotlib 3.9
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    # the same 300 training matches in every panel (seeded, so the figure is reproducible)
    sample_idx = np.random.default_rng(42).choice(len(X2_train), size=min(300, len(X2_train)), replace=False)

    for ax, (title, model) in zip(axes, models):
        Z = model.predict(grid)
        Z = Z.reshape(xx.shape)
        
        # Contour fill: 0: Home (blue), 1: Draw (white/gray), 2: Away (red)
        ax.contourf(xx, yy, Z, alpha=0.35, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#6baed6", "#fdae6b", "#e6550d"])
        ax.contour(xx, yy, Z, levels=[0.5, 1.5], colors="black", linewidths=1.2)
        
        # Subsample scatter points for clarity (300 points)
        scatter = ax.scatter(
            X2_train[sample_idx, 0], X2_train[sample_idx, 1],
            c=y_train[sample_idx], cmap="coolwarm",
            edgecolors="k", s=30, alpha=0.75
        )
        
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Δ PC1 (Attacking Dominance Clash)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Δ PC2 (Physical Aggression Clash)", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        
    plt.suptitle("Geometric Decision Boundary Comparison on 2D Tactical Archetype Space", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    bound_path = os.path.join(assets_dir, "decision_boundary_comparison.png")
    plt.savefig(bound_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved 2D Decision Boundary comparison plot to {bound_path}")

def main():
    assets_dir = ASSETS_DIR
    models_dir = MODELS_DIR
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load Chronological Splits
    splits = load_temporal_splits(include_tactical=True)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    features = splits["feature_cols"]
    
    # 1. Decision Tree
    best_dt, dt_params, dt_tr, dt_val, dt_te = run_decision_tree_experiments(
        X_train, y_train, X_val, y_val, X_test, y_test, assets_dir
    )
    
    # 2. Support Vector Machines
    best_lin_svm, c_lin, lin_tr, lin_val, lin_te, \
    best_rbf_svm, rbf_params, rbf_tr, rbf_val, rbf_te = run_svm_experiments(
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    
    # 3. Random Forest
    best_rf, rf_trees, rf_tr, rf_val, rf_te = run_random_forest_experiments(
        X_train, y_train, X_val, y_val, X_test, y_test, features, assets_dir
    )
    
    # 4. 2D Decision Boundary Visualizations
    plot_2d_decision_boundaries(X_train, y_train, features, assets_dir)

    # 5. Reference points: class frequencies and plain logistic regression
    majority_name, base_ev, c_lr, lr_ev = run_baselines(X_train, y_train, X_val, y_val, X_test, y_test)

    # 6. Compile Classical Models Benchmark Table
    summary_rows = [
        {
            "Model": "Decision Tree (Pruned)",
            "Hyperparameters": f"criterion={dt_params['criterion']}, max_depth={dt_params['max_depth']}",
            "Train Acc": dt_tr["accuracy"],
            "Val Acc": dt_val["accuracy"],
            "Test Acc": dt_te["accuracy"],
            "Macro F1": dt_te["macro_f1"],
            "Draw F1": dt_te["draw_f1"],
            "Log-Loss": dt_te["log_loss"]
        },
        {
            "Model": "Support Vector Machine (Linear)",
            "Hyperparameters": f"kernel=linear, C={c_lin}",
            "Train Acc": lin_tr["accuracy"],
            "Val Acc": lin_val["accuracy"],
            "Test Acc": lin_te["accuracy"],
            "Macro F1": lin_te["macro_f1"],
            "Draw F1": lin_te["draw_f1"],
            "Log-Loss": lin_te["log_loss"]
        },
        {
            "Model": "Support Vector Machine (RBF)",
            "Hyperparameters": f"kernel=rbf, C={rbf_params['C']}, gamma={rbf_params['gamma']}",
            "Train Acc": rbf_tr["accuracy"],
            "Val Acc": rbf_val["accuracy"],
            "Test Acc": rbf_te["accuracy"],
            "Macro F1": rbf_te["macro_f1"],
            "Draw F1": rbf_te["draw_f1"],
            "Log-Loss": rbf_te["log_loss"]
        },
        {
            "Model": "Random Forest (Bagging + OOB)",
            "Hyperparameters": f"n_estimators={rf_trees}, max_depth=6, OOB={best_rf.oob_score_:.3f}",
            "Train Acc": rf_tr["accuracy"],
            "Val Acc": rf_val["accuracy"],
            "Test Acc": rf_te["accuracy"],
            "Macro F1": rf_te["macro_f1"],
            "Draw F1": rf_te["draw_f1"],
            "Log-Loss": rf_te["log_loss"]
        },
        {
            "Model": "Logistic Regression (Multinomial)",
            "Hyperparameters": f"C={c_lr} (reference: simplest probabilistic classifier)",
            "Train Acc": lr_ev["train"]["accuracy"],
            "Val Acc": lr_ev["val"]["accuracy"],
            "Test Acc": lr_ev["test"]["accuracy"],
            "Macro F1": lr_ev["test"]["macro_f1"],
            "Draw F1": lr_ev["test"]["draw_f1"],
            "Log-Loss": lr_ev["test"]["log_loss"]
        },
        {
            "Model": "Baseline: Class Frequencies",
            "Hyperparameters": f"always predicts a {majority_name}; probabilities = training-season frequencies",
            "Train Acc": base_ev["train"]["accuracy"],
            "Val Acc": base_ev["val"]["accuracy"],
            "Test Acc": base_ev["test"]["accuracy"],
            "Macro F1": base_ev["test"]["macro_f1"],
            "Draw F1": base_ev["test"]["draw_f1"],
            "Log-Loss": base_ev["test"]["log_loss"]
        }
    ]
    
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "="*50)
    print("CLASSICAL MODELS BENCHMARK TABLE")
    print("="*50)
    print(df_summary.to_string(index=False))
    
    # Save artifacts
    results_path = os.path.join(RESULTS_DIR, "classical_models.csv")
    df_summary.to_csv(results_path, index=False)
    joblib.dump(best_dt, os.path.join(models_dir, "dt_best.pkl"))
    joblib.dump(best_lin_svm, os.path.join(models_dir, "svm_linear_best.pkl"))
    joblib.dump(best_rbf_svm, os.path.join(models_dir, "svm_rbf_best.pkl"))
    joblib.dump(best_rf, os.path.join(models_dir, "rf_best.pkl"))
    print(f"\nModels saved to {models_dir}; results table saved to {results_path}")

if __name__ == "__main__":
    main()

