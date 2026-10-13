## ADDED Requirements

### Requirement: Optional reply head
When built with a reply head, the network SHALL have a third output: a linear layer of 4674 logits on the same features
the policy head's final linear layer reads (the policy head's 1×1 convolution, BatchNorm and ReLU, flattened). The
reply head SHALL be zero-initialised. Play, rollouts and evaluation SHALL use only the policy and value outputs. A
checkpoint without the reply head SHALL load with the head at its initial state, and one with it SHALL load into a
network built without it by ignoring the head.

#### Scenario: Fresh head predicts uniformly
- **WHEN** a network with a fresh reply head evaluates any position with a legal-move mask of 20 moves
- **THEN** the reply head's masked softmax gives each of the 20 moves probability 0.05, and the policy and value
  outputs equal those of the same weights without the head

#### Scenario: Old checkpoint
- **WHEN** B64's checkpoint loads into a network built with a reply head
- **THEN** every other parameter equals B64's and the reply head's weights are all zero
