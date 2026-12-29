# CIFAR-10 CNN modeling study

## Scope and method

This report presents the actual Part A runs. The experiment used 45,000 training images, 5,000 validation images, and the standard 10,000-image test set.

Each of the 11 configurations ran for 10 epochs with seeds [42, 123, 2026]. A fixed stratified split uses 4,500 training and 500 validation images per class. Only the training partition determines channel normalization. The experiment uses no augmentation, Adam with learning rate 0.001, batch size 128, no weight decay, and no learning-rate schedule.

The reference contains three 3×3 convolutions with 16, 32, and 64 output channels, BatchNorm after each convolution, ReLU, and 2×2 max pooling after the first two convolutions. Global average pooling and a 64-to-10 linear layer produce class logits. Cross-entropy loss trains the mutually exclusive class labels. Dropout configurations add Dropout2d(0.2) after every convolution block and Dropout(0.3) before the classifier.

For two convolution layers, widths are [32, 64]. For four layers, widths are [16, 32, 64, 64]. The classifier width stays fixed. Depth changes parameter count and capacity. Pooling ablations change only the number of early max-pool layers. Every model retains one final global average pooling operation, which is not included in the max-pool count.

The experiment chooses the epoch with highest validation accuracy for each run, breaking ties with lower loss. It selects the final configuration using mean best-checkpoint validation accuracy across seeds. Only that selected configuration receives test evaluation. The reported test result averages individual models, not ensemble predictions.

## Complete results

Accuracy and loss refer to each seed's validation-selected checkpoint. ± denotes sample standard deviation across three seeds. Gap means training accuracy minus validation accuracy in percentage points, with both measured in evaluation mode.

| Configuration | Val. accuracy | Val. loss | Train eval. accuracy | Gap (pp) | Parameters | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|
| reference | 65.69 ± 0.48% | 0.9812 | 67.60% | 1.91 | 24,458 | 44.7 |
| no_bn_no_dropout | 58.37 ± 0.63% | 1.1776 | 59.44% | 1.07 | 24,234 | 34.0 |
| dropout_only | 49.55 ± 0.52% | 1.4356 | 50.21% | 0.66 | 24,234 | 37.9 |
| bn_and_dropout | 52.91 ± 0.12% | 1.3431 | 54.04% | 1.13 | 24,458 | 49.6 |
| conv_2 | 57.01 ± 0.55% | 1.2247 | 57.97% | 0.96 | 20,234 | 64.9 |
| conv_4 | 71.95 ± 0.40% | 0.8150 | 76.43% | 4.49 | 61,514 | 58.9 |
| pool_1 | 62.59 ± 1.36% | 1.0548 | 63.77% | 1.17 | 24,458 | 65.7 |
| pool_3 | 66.33 ± 0.66% | 0.9625 | 69.45% | 3.11 | 24,458 | 44.6 |
| leaky_relu | 64.61 ± 0.77% | 0.9979 | 66.83% | 2.22 | 24,458 | 45.1 |
| elu | 64.27 ± 0.67% | 1.0173 | 65.87% | 1.61 | 24,458 | 63.0 |
| tanh | 60.69 ± 0.73% | 1.1060 | 62.77% | 2.08 | 24,458 | 59.9 |

## Findings

1. **Batch Normalization and Dropout:** BatchNorm alone changes validation accuracy by +7.32 percentage points relative to neither. Dropout alone changes it by -8.82 percentage points. Adding dropout to BatchNorm changes it by -12.78 percentage points. These conditional differences describe the BN/dropout interaction within this budget.

2. **Convolution depth:** 4 convolutions give the highest mean validation accuracy in the depth study (71.95%). The depth study also changes capacity. Compare parameter counts and training time before attributing the improvement to layer count alone.

3. **Pooling:** 3 max-pool layers give the highest mean validation accuracy in the pooling study (66.33%). All three pooling configurations have 24,458 trainable parameters. More pooling reduces spatial resolution and can reduce compute.

4. **Activation:** relu has the highest mean validation accuracy among the activation choices (65.69%). The comparison fixes initialization and learning rate. It does not establish the best possible performance after separately tuning each activation.

## Selected model and test performance

The selected configuration is **conv_4**. Its test accuracy is **71.84 ± 0.36%** and its test cross-entropy loss is **0.8197 ± 0.0140**.

| Seed | Test accuracy | Test loss |
|---|---:|---:|
| 42 | 72.25% | 0.8057 |
| 123 | 71.71% | 0.8337 |
| 2026 | 71.57% | 0.8196 |

## Interpretation and limits

This is a short-budget study of a compact CNN. Ten epochs and no augmentation do not establish converged CIFAR-10 performance. If learning curves continue to improve at epoch 10, a longer run may change the ranking. Three seeds estimate training variability on one fixed split, not uncertainty over all possible splits. No statistical significance claim follows from the displayed standard deviations. The independent depth, pooling, and activation studies share a reference. A model combining all axis winners requires another experiment because interactions may change the result.

Training curves use minibatch metrics while parameters change, with dropout active in dropout runs. They are not equivalent to training metrics in evaluation mode. The generalization-gap table instead evaluates the selected checkpoint on the entire training partition with dropout disabled.

The measured environment used PyTorch 2.14.1+cpu, Python 3.12.14, cpu, 8 CPU threads, and bf16 autocast. Weights, optimizer state operations, and cross-entropy accumulation use float32. Timing is the sum of optimization-loop wall time and excludes data download, validation, and plotting. Hardware, numerical precision, library versions, or concurrency can change runtime and sometimes accuracy.

## Direct comparison with Claude Code

Compare the same metric on the same partition. The ablation tables use validation accuracy. The final selected-model result uses test accuracy. Match split indices, normalization, batch size, seeds, epochs, optimizer, augmentation, architecture, checkpoint policy, and numerical precision. If any differ, describe the result as a comparison of implementations and training settings. The experiment cannot isolate the effect of the coding assistant from those changes. For matching results, subtract this run's percentage accuracy from Claude Code's percentage accuracy to obtain a difference in percentage points. Compare time only on the same hardware.

## Sources

- Alex Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images*, Chapter 3. CIFAR dataset and official archive: https://www.cs.toronto.edu/~kriz/cifar.html
- PyTorch BatchNorm2d: https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html
- PyTorch Dropout2d: https://docs.pytorch.org/docs/2.14/generated/torch.nn.Dropout2d.html
- PyTorch CrossEntropyLoss: https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html
- All performance values come from the accompanying raw run logs.
