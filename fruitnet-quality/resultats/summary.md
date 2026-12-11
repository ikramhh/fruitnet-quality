| Famille | Méthode | Macro-F1 | Acc. équilibrée | Accuracy |
|---|---|---|---|---|
| F2 Ensembles | stacking[classic+dinov2_vits14] | 0.740 ± 0.148 | 0.818 | 0.827 |
| F2 Ensembles | dinov2_vits14+adaboost | 0.737 ± 0.162 | 0.760 | 0.826 |
| F2 Ensembles | dinov2_vits14+xgboost | 0.728 ± 0.179 | 0.759 | 0.827 |
| F2 Ensembles | dinov2_vits14+random_forest | 0.725 ± 0.183 | 0.728 | 0.831 |
| F1 Représentations apprises | resnet50+finetune_layer4 | 0.724 ± 0.151 | 0.776 | 0.824 |
| F1 Représentations apprises | mae_vitb16+linear_probe | 0.723 ± 0.144 | 0.776 | 0.787 |
| F1 Représentations apprises | vit_b16+linear_probe | 0.716 ± 0.162 | 0.756 | 0.786 |
| F1 Représentations apprises | dinov2_vits14+linear_probe | 0.709 ± 0.187 | 0.755 | 0.797 |
| F2 Ensembles | classic+xgboost | 0.692 ± 0.107 | 0.737 | 0.784 |
| Baseline (manuel) | classic+svm_rbf | 0.691 ± 0.088 | 0.723 | 0.780 |
| F2 Ensembles | classic+random_forest | 0.687 ± 0.101 | 0.726 | 0.774 |
| F1 Représentations apprises | resnet50+linear_probe | 0.684 ± 0.193 | 0.740 | 0.784 |
| F2 Ensembles | classic+adaboost | 0.680 ± 0.090 | 0.722 | 0.779 |
| F1 Représentations apprises | dinov2_vits14+knn_probe | 0.661 ± 0.158 | 0.711 | 0.762 |
| F1 Représentations apprises | vit_b16+knn_probe | 0.646 ± 0.166 | 0.709 | 0.743 |
| Baseline (manuel) | classic+logreg | 0.629 ± 0.095 | 0.683 | 0.722 |
| F1 Représentations apprises | resnet50+knn_probe | 0.624 ± 0.130 | 0.693 | 0.721 |
| Baseline (manuel) | classic+knn | 0.580 ± 0.091 | 0.668 | 0.662 |
| F1 Représentations apprises | mae_vitb16+knn_probe | 0.567 ± 0.073 | 0.607 | 0.640 |
| F1 Représentations apprises | autoencoder+knn_probe | 0.527 ± 0.111 | 0.576 | 0.590 |
| Baseline (manuel) | classic+naive_bayes | 0.509 ± 0.111 | 0.612 | 0.576 |
| F1 Représentations apprises | autoencoder+linear_probe | 0.486 ± 0.164 | 0.612 | 0.527 |

**F3 — CBIR** (requêtes = fruit non vu, base = 5 autres fruits)

| Caractéristiques | Distance | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| autoencoder | euclidean_l2norm | 0.652 | 0.629 | 0.622 | 0.514 |
| autoencoder | cosine | 0.652 | 0.629 | 0.622 | 0.514 |
| autoencoder | manhattan | 0.627 | 0.594 | 0.578 | 0.494 |
| autoencoder | euclidean | 0.617 | 0.590 | 0.576 | 0.492 |
| autoencoder | chebyshev | 0.564 | 0.558 | 0.551 | 0.470 |
| autoencoder | mahalanobis_pca | 0.598 | 0.568 | 0.552 | 0.459 |
| autoencoder | hasard | 0.437 | 0.437 | 0.437 | 0.437 |
| classic | euclidean_l2norm | 0.681 | 0.665 | 0.653 | 0.546 |
| classic | cosine | 0.681 | 0.665 | 0.653 | 0.546 |
| classic | manhattan | 0.721 | 0.700 | 0.687 | 0.526 |
| classic | euclidean | 0.683 | 0.671 | 0.661 | 0.511 |
| classic | mahalanobis_pca | 0.695 | 0.678 | 0.674 | 0.488 |
| classic | chebyshev | 0.620 | 0.606 | 0.592 | 0.469 |
| classic | hasard | 0.437 | 0.437 | 0.437 | 0.437 |
| dinov2_vits14 | euclidean_l2norm | 0.758 | 0.752 | 0.752 | 0.554 |
| dinov2_vits14 | cosine | 0.758 | 0.752 | 0.752 | 0.554 |
| dinov2_vits14 | euclidean | 0.780 | 0.774 | 0.756 | 0.554 |
| dinov2_vits14 | manhattan | 0.782 | 0.774 | 0.757 | 0.551 |
| dinov2_vits14 | chebyshev | 0.736 | 0.716 | 0.705 | 0.505 |
| dinov2_vits14 | mahalanobis_pca | 0.709 | 0.696 | 0.681 | 0.491 |
| dinov2_vits14 | hasard | 0.437 | 0.437 | 0.437 | 0.437 |
| resnet50 | euclidean_l2norm | 0.741 | 0.743 | 0.738 | 0.535 |
| resnet50 | cosine | 0.741 | 0.743 | 0.738 | 0.535 |
| resnet50 | manhattan | 0.699 | 0.691 | 0.686 | 0.496 |
| resnet50 | euclidean | 0.663 | 0.659 | 0.671 | 0.495 |
| resnet50 | mahalanobis_pca | 0.682 | 0.660 | 0.657 | 0.481 |
| resnet50 | chebyshev | 0.550 | 0.550 | 0.563 | 0.458 |
| resnet50 | hasard | 0.437 | 0.437 | 0.437 | 0.437 |