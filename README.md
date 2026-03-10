## Model
- The model is a deep fully connected neural network designed for high-dimensional input representations.
- The input is flattened and processed through a sequence of five hidden layers with dimensionalities:
  2048 -> 2048 -> 2048 -> 1024 -> 512.
- Each hidden layer follows the structure:
  Linear transformation, Batch Normalization, GELU activation, and Dropout.
- Dropout probabilities are gradually reduced across layers (0.2, 0.15, 0.1) to mitigate overfitting while preserving representational capacity in deeper stages.
- The final layer is a linear projection to the target output space.
- The network supports configurable weight initialization strategies, including Xavier and Kaiming variants.

## Training Strategy
- **Loss Function**: Cross-entropy loss with label smoothing (ε = 0.1) to improve generalization and reduce prediction overconfidence.
- **Optimizer**: AdamW optimizer with configurable learning rate and weight decay.
- **Learning Rate Scheduling**:
  - Cosine Annealing with a minimum learning rate of 1e-6, or
  - Reduce-on-Plateau scheduling based on validation accuracy.
- **Warm-up Strategy**: A linear learning rate warm-up is applied during the first five training epochs.
- **Numerical Precision**: Training is performed using automatic mixed precision with gradient scaling to improve computational efficiency.
- **Gradient Clipping**: Gradients are clipped to a maximum norm of 1.0 to prevent exploding gradients.
## Augmentations
- No data augmentation techniques were applied.

## Notebook Execution
- All hyperparameters are specified via the `config` dictionary.
- The notebook is intended to be executed sequentially from top to bottom.
- For ReduceLROnPlateau scheduling, the scheduler should be stepped using the validation accuracy metric.