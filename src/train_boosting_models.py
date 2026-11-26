import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report
import xgboost as xgb

from dataset_temporal import load_temporal_splits
from config import MODELS_DIR, ASSETS_DIR, RESULTS_DIR

def evaluate_predictions(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    # Target: 0: Home, 1: Draw, 2: Away
    draw_f1 = f1_score(y_true == 1, y_pred == 1, zero_division=0)
    loss = log_loss(y_true, y_prob) if y_prob is not None else np.nan
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "draw_f1": round(draw_f1, 4),
        "log_loss": round(loss, 4) if not np.isnan(loss) else None
    }

def run_adaboost_with_tracking(X_train, y_train, X_val, y_val, X_test, y_test, n_estimators=100, assets_dir=None):
    """
    Train AdaBoost and explicitly log:
    - Base learner error rate: epsilon_t = sum(w_i * I(h_t(x_i) != y_i))
    - Estimator weight / step size (multi-class SAMME, as in scikit-learn):
          alpha_t = eta * [ln((1 - epsilon_t) / epsilon_t) + ln(K - 1)],  eta = learning rate
      alpha_t > 0 needs epsilon_t < 1 - 1/K (random guessing among K = 3 classes is 2/3, not 1/2)
    - Sample weight distribution dynamics: w_i^(t+1)
    - Staged training and validation loss across iterations.
    """
    print("\n" + "="*55)
    print("1. Running AdaBoost (Tracking alpha_t & Sample Weights w_i)")
    print("="*55)
    
    n_samples = len(X_train)
    K = 3 # 3-class classification (Home, Draw, Away)
    
    # Custom stage-wise logging of mathematical quantities from lecture notes p. 20-22
    sample_weights = np.ones(n_samples) / n_samples
    alpha_history = []
    error_history = []
    sample_weight_std_history = [] # Tracks how sample weights spread over hard-to-classify fixtures
    
    # Fit standard AdaBoost SAMME
    base_estimator = DecisionTreeClassifier(max_depth=2, random_state=42)
    ada = AdaBoostClassifier(
        estimator=base_estimator,
        n_estimators=n_estimators,
        # algorithm="SAMME" was removed in scikit-learn 1.8; SAMME is now the only (default) algorithm
        learning_rate=0.8,
        random_state=42
    )
    ada.fit(X_train, y_train)
    
    # Extract alpha_t and stage-wise errors from trained estimators
    for t, (tree, alpha) in enumerate(zip(ada.estimators_, ada.estimator_weights_)):
        preds = tree.predict(X_train)
        misclassified = (preds != y_train)
        # Weighted error epsilon_t
        weighted_error = np.dot(sample_weights, misclassified) / np.sum(sample_weights)
        error_history.append(weighted_error)
        alpha_history.append(alpha)
        
        # Theoretical update: w_i <- w_i * exp(alpha * I(misclassified))
        sample_weights *= np.exp(alpha * misclassified)
        sample_weights /= np.sum(sample_weights) # Re-normalize
        sample_weight_std_history.append(np.std(sample_weights))
        
    # Stage-wise loss across iterations
    ada_train_losses = []
    ada_val_losses = []
    
    for tr_prob, val_prob in zip(ada.staged_predict_proba(X_train), ada.staged_predict_proba(X_val)):
        ada_train_losses.append(log_loss(y_train, tr_prob))
        ada_val_losses.append(log_loss(y_val, val_prob))
        
    # Plot AdaBoost Alpha Dynamics & Sample Weight Dispersion
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    eta = ada.learning_rate
    ax1.plot(range(1, n_estimators + 1), alpha_history, color="#1f77b4", linewidth=2,
             label=r"Estimator Weight $\alpha_t = \eta\,[\ln(\frac{1-\epsilon_t}{\epsilon_t}) + \ln(K-1)]$, $\eta$ = " + f"{eta}")
    ax1.plot(range(1, n_estimators + 1), error_history, color="#d62728", linestyle="--", linewidth=1.8, label=r"Weighted Error $\epsilon_t$")
    ax1.axhline(1 - 1 / K, color="gray", linestyle=":", alpha=0.8,
                label=r"Random Guess Threshold $\epsilon = 1 - 1/K$ = " + f"{1 - 1 / K:.3f} (K = {K})")
    ax1.set_title("AdaBoost Step Size Dynamics across Rounds", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Boosting Round (t)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Metric Value", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True)
    
    ax2.plot(range(1, n_estimators + 1), sample_weight_std_history, color="#2ca02c", linewidth=2.2)
    ax2.set_title(r"Sample Weight Dispersion $\sigma(w_i^{(t)})$ over Hard Fixtures", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Boosting Round (t)", fontsize=10, fontweight="bold")
    ax2.set_ylabel(r"Standard Deviation of $w_i$", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    plt.suptitle("AdaBoost Mathematical Mechanics (Lecture Notes p. 20–22)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    ada_plot_path = os.path.join(assets_dir, "adaboost_alpha_dynamics.png")
    plt.savefig(ada_plot_path, dpi=200)
    plt.close()
    print(f"Saved AdaBoost alpha dynamics plot to {ada_plot_path}")
    
    # Final evaluation
    tr_pred = ada.predict(X_train)
    val_pred = ada.predict(X_val)
    val_prob = ada.predict_proba(X_val)
    te_pred = ada.predict(X_test)
    te_prob = ada.predict_proba(X_test)
    
    ada_eval_tr = evaluate_predictions(y_train, tr_pred)
    ada_eval_val = evaluate_predictions(y_val, val_pred, val_prob)
    ada_eval_te = evaluate_predictions(y_test, te_pred, te_prob)
    
    print(f"AdaBoost Results (n_estimators={n_estimators}):")
    print(f"  Train Acc: {ada_eval_tr['accuracy']:.4f}")
    print(f"  Val   Acc: {ada_eval_val['accuracy']:.4f} | Macro F1: {ada_eval_val['macro_f1']:.4f} | Draw F1: {ada_eval_val['draw_f1']:.4f} | Loss: {ada_eval_val['log_loss']}")
    print(f"  Test  Acc: {ada_eval_te['accuracy']:.4f} | Macro F1: {ada_eval_te['macro_f1']:.4f} | Draw F1: {ada_eval_te['draw_f1']:.4f} | Loss: {ada_eval_te['log_loss']}")
    
    return ada, ada_train_losses, ada_val_losses, ada_eval_tr, ada_eval_val, ada_eval_te

def run_gradient_boosting(X_train, y_train, X_val, y_val, X_test, y_test, n_estimators=100):
    """
    Train Gradient Boosting Machine (GBM) via functional gradient descent on pseudo-residuals:
    r_it = - dL / df = y_it - p_it (Lecture notes p. 24).
    """
    print("\n" + "="*55)
    print("2. Running Gradient Boosting (GBM via Pseudo-Residuals)")
    print("="*55)
    
    gbm = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42
    )
    gbm.fit(X_train, y_train)
    
    # Stage-wise log loss
    gbm_train_losses = []
    gbm_val_losses = []
    
    for tr_prob, val_prob in zip(gbm.staged_predict_proba(X_train), gbm.staged_predict_proba(X_val)):
        gbm_train_losses.append(log_loss(y_train, tr_prob))
        gbm_val_losses.append(log_loss(y_val, val_prob))
        
    tr_pred = gbm.predict(X_train)
    val_pred = gbm.predict(X_val)
    val_prob = gbm.predict_proba(X_val)
    te_pred = gbm.predict(X_test)
    te_prob = gbm.predict_proba(X_test)
    
    gbm_eval_tr = evaluate_predictions(y_train, tr_pred)
    gbm_eval_val = evaluate_predictions(y_val, val_pred, val_prob)
    gbm_eval_te = evaluate_predictions(y_test, te_pred, te_prob)
    
    print(f"Gradient Boosting Results (n_estimators={n_estimators}, lr=0.05, max_depth=3):")
    print(f"  Train Acc: {gbm_eval_tr['accuracy']:.4f}")
    print(f"  Val   Acc: {gbm_eval_val['accuracy']:.4f} | Macro F1: {gbm_eval_val['macro_f1']:.4f} | Draw F1: {gbm_eval_val['draw_f1']:.4f} | Loss: {gbm_eval_val['log_loss']}")
    print(f"  Test  Acc: {gbm_eval_te['accuracy']:.4f} | Macro F1: {gbm_eval_te['macro_f1']:.4f} | Draw F1: {gbm_eval_te['draw_f1']:.4f} | Loss: {gbm_eval_te['log_loss']}")
    
    return gbm, gbm_train_losses, gbm_val_losses, gbm_eval_tr, gbm_eval_val, gbm_eval_te

def run_xgboost_2nd_order(X_train, y_train, X_val, y_val, X_test, y_test, n_estimators=100):
    """
    Train XGBoost utilizing 2nd-order Taylor expansions of the objective:
    g_i = dL / d_y_hat (gradient), h_i = d^2 L / d_y_hat^2 (Hessian curvature).
    Lecture notes p. 25.
    """
    print("\n" + "="*55)
    print("3. Running XGBoost (2nd-Order Taylor Expansion & L2 Regularization)")
    print("="*55)
    
    xgb_clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.5,   # L2 leaf weight regularization (lambda on p. 25)
        gamma=0.2,        # Minimum split loss reduction (gamma on p. 25)
        eval_metric="mlogloss",
        random_state=42
    )
    
    eval_set = [(X_train, y_train), (X_val, y_val)]
    xgb_clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
    
    evals_result = xgb_clf.evals_result()
    xgb_train_losses = evals_result["validation_0"]["mlogloss"]
    xgb_val_losses = evals_result["validation_1"]["mlogloss"]
    
    tr_pred = xgb_clf.predict(X_train)
    val_pred = xgb_clf.predict(X_val)
    val_prob = xgb_clf.predict_proba(X_val)
    te_pred = xgb_clf.predict(X_test)
    te_prob = xgb_clf.predict_proba(X_test)
    
    xgb_eval_tr = evaluate_predictions(y_train, tr_pred)
    xgb_eval_val = evaluate_predictions(y_val, val_pred, val_prob)
    xgb_eval_te = evaluate_predictions(y_test, te_pred, te_prob)
    
    print(f"XGBoost Results (n_estimators={n_estimators}, lr=0.05, max_depth=3, lambda=1.5):")
    print(f"  Train Acc: {xgb_eval_tr['accuracy']:.4f}")
    print(f"  Val   Acc: {xgb_eval_val['accuracy']:.4f} | Macro F1: {xgb_eval_val['macro_f1']:.4f} | Draw F1: {xgb_eval_val['draw_f1']:.4f} | Loss: {xgb_eval_val['log_loss']}")
    print(f"  Test  Acc: {xgb_eval_te['accuracy']:.4f} | Macro F1: {xgb_eval_te['macro_f1']:.4f} | Draw F1: {xgb_eval_te['draw_f1']:.4f} | Loss: {xgb_eval_te['log_loss']}")
    
    return xgb_clf, xgb_train_losses, xgb_val_losses, xgb_eval_tr, xgb_eval_val, xgb_eval_te

def plot_loss_convergence_comparison(ada_tr, ada_val, gbm_tr, gbm_val, xgb_tr, xgb_val, assets_dir):
    """
    Plot stage-wise Multi-Class Log-Loss curves for AdaBoost vs GBM vs XGBoost.
    """
    print("\n" + "="*55)
    print("4. Plotting Boosting Convergence Curves (AdaBoost vs GBM vs XGBoost)")
    print("="*55)
    
    rounds = range(1, len(ada_tr) + 1)
    
    plt.figure(figsize=(11, 6))
    
    # Train curves (dotted)
    plt.plot(rounds, ada_tr, color="#e6550d", linestyle=":", alpha=0.5, label="AdaBoost (Train)")
    plt.plot(rounds, gbm_tr, color="#1f77b4", linestyle=":", alpha=0.5, label="GBM 1st-Order (Train)")
    plt.plot(rounds, xgb_tr, color="#2ca02c", linestyle=":", alpha=0.5, label="XGBoost 2nd-Order (Train)")
    
    # Validation curves (solid, thick)
    plt.plot(rounds, ada_val, color="#e6550d", linewidth=2.2, label="AdaBoost (Val Loss)")
    plt.plot(rounds, gbm_val, color="#1f77b4", linewidth=2.2, label="GBM 1st-Order (Val Loss)")
    plt.plot(rounds, xgb_val, color="#2ca02c", linewidth=2.5, label="XGBoost 2nd-Order (Val Loss)")
    
    # Mark minima
    min_xgb_idx = np.argmin(xgb_val) + 1
    min_xgb_val = np.min(xgb_val)
    plt.plot(min_xgb_idx, min_xgb_val, marker="*", color="black", markersize=12, label=f"Optimal XGBoost (Round {min_xgb_idx}, Loss={min_xgb_val:.3f})")
    
    plt.title("Boosting Convergence Comparison: Multi-Class Cross-Entropy Loss Across Rounds", fontsize=12, fontweight="bold")
    plt.xlabel("Boosting Iteration (Number of Estimators)", fontsize=11, fontweight="bold")
    plt.ylabel("Multi-Class Log-Loss", fontsize=11, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    
    conv_path = os.path.join(assets_dir, "boosting_loss_convergence.png")
    plt.savefig(conv_path, dpi=200)
    plt.close()
    print(f"Saved Boosting Loss Convergence comparison to {conv_path}")

def plot_feature_importance_comparison(gbm, xgb_clf, feature_names, assets_dir):
    """
    Compare top feature importances between 1st-order GBM and 2nd-order XGBoost.
    """
    print("\n" + "="*55)
    print("5. Plotting Boosting Feature Importance Comparison")
    print("="*55)
    
    gbm_imp = gbm.feature_importances_
    xgb_imp = xgb_clf.feature_importances_
    
    top_indices = np.argsort(xgb_imp)[::-1][:12]
    top_cols = [feature_names[i] for i in top_indices]
    
    df_imp = pd.DataFrame({
        "Feature": top_cols,
        "GBM": gbm_imp[top_indices],
        "XGBoost": xgb_imp[top_indices]
    })
    
    y = np.arange(len(top_cols))
    height = 0.35
    
    plt.figure(figsize=(11, 7))
    plt.barh(y + height/2, df_imp["GBM"][::-1], height, label="Gradient Boosting (GBM)", color="#1f77b4", alpha=0.85)
    plt.barh(y - height/2, df_imp["XGBoost"][::-1], height, label="XGBoost (2nd-Order)", color="#2ca02c", alpha=0.85)
    
    plt.yticks(y, top_cols[::-1], fontsize=9.5)
    plt.xlabel("Relative Feature Importance (Gain / Impurity Reduction)", fontsize=11, fontweight="bold")
    plt.title("Top Feature Importances: Gradient Boosting vs. XGBoost", fontsize=12, fontweight="bold")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    
    imp_path = os.path.join(assets_dir, "boosting_feature_importances.png")
    plt.savefig(imp_path, dpi=200)
    plt.close()
    print(f"Saved Feature Importance comparison to {imp_path}")

def main():
    assets_dir = ASSETS_DIR
    models_dir = MODELS_DIR
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    splits = load_temporal_splits(include_tactical=True)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    features = splits["feature_cols"]
    
    # 1. AdaBoost
    ada, ada_tr_loss, ada_val_loss, ada_tr, ada_val, ada_te = run_adaboost_with_tracking(
        X_train, y_train, X_val, y_val, X_test, y_test, n_estimators=100, assets_dir=assets_dir
    )
    
    # 2. Gradient Boosting (GBM)
    gbm, gbm_tr_loss, gbm_val_loss, gbm_tr, gbm_val, gbm_te = run_gradient_boosting(
        X_train, y_train, X_val, y_val, X_test, y_test, n_estimators=100
    )
    
    # 3. XGBoost
    xgb_clf, xgb_tr_loss, xgb_val_loss, xgb_tr, xgb_val, xgb_te = run_xgboost_2nd_order(
        X_train, y_train, X_val, y_val, X_test, y_test, n_estimators=100
    )
    
    # 4. Plots
    plot_loss_convergence_comparison(
        ada_tr_loss, ada_val_loss,
        gbm_tr_loss, gbm_val_loss,
        xgb_tr_loss, xgb_val_loss,
        assets_dir
    )
    plot_feature_importance_comparison(gbm, xgb_clf, features, assets_dir)
    
    # 5. Compile Boosting Benchmark Table
    summary_rows = [
        {
            "Model": "AdaBoost (SAMME)",
            "Optimization Paradigm": "Exponential Loss Minimization",
            "Train Acc": ada_tr["accuracy"],
            "Val Acc": ada_val["accuracy"],
            "Test Acc": ada_te["accuracy"],
            "Macro F1": ada_te["macro_f1"],
            "Draw F1": ada_te["draw_f1"],
            "Log-Loss": ada_te["log_loss"]
        },
        {
            "Model": "Gradient Boosting (GBM)",
            "Optimization Paradigm": "1st-Order Functional Gradient (Residuals)",
            "Train Acc": gbm_tr["accuracy"],
            "Val Acc": gbm_val["accuracy"],
            "Test Acc": gbm_te["accuracy"],
            "Macro F1": gbm_te["macro_f1"],
            "Draw F1": gbm_te["draw_f1"],
            "Log-Loss": gbm_te["log_loss"]
        },
        {
            "Model": "XGBoost",
            "Optimization Paradigm": "2nd-Order Taylor (Gradient + Hessian)",
            "Train Acc": xgb_tr["accuracy"],
            "Val Acc": xgb_val["accuracy"],
            "Test Acc": xgb_te["accuracy"],
            "Macro F1": xgb_te["macro_f1"],
            "Draw F1": xgb_te["draw_f1"],
            "Log-Loss": xgb_te["log_loss"]
        }
    ]
    
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "="*55)
    print("BOOSTING MODELS BENCHMARK TABLE")
    print("="*55)
    print(df_summary.to_string(index=False))
    
    # Save artifacts
    results_path = os.path.join(RESULTS_DIR, "boosting_models.csv")
    df_summary.to_csv(results_path, index=False)
    joblib.dump(ada, os.path.join(models_dir, "adaboost_best.pkl"))
    joblib.dump(gbm, os.path.join(models_dir, "gbm_best.pkl"))
    joblib.dump(xgb_clf, os.path.join(models_dir, "xgboost_best.pkl"))
    print(f"\nModels saved to {models_dir}; results table saved to {results_path}")

if __name__ == "__main__":
    main()

