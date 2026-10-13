## ADDED Requirements

### Requirement: Optional reply head
When built with a reply head, the network SHALL have a third output on the shared trunk with its own layers: a 1×1
convolution to 32 channels, BatchNorm, ReLU, flatten and a linear layer of 4674 logits. It SHALL share no parameters
with the policy head. Its final linear layer SHALL be zero-initialised. Play, rollouts and evaluation SHALL use only the policy and value outputs. A
checkpoint without the reply head SHALL load with the head at its initial state, and one with it SHALL load into a
network built without it by ignoring the head.

#### Scenario: Fresh head predicts uniformly
- **WHEN** a network with a fresh reply head evaluates any position with a legal-move mask of 20 moves
- **THEN** the reply head's masked softmax gives each of the 20 moves probability 0.05, and the policy and value
  outputs equal those of the same weights without the head

#### Scenario: Old checkpoint
- **WHEN** B64's checkpoint loads into a network built with a reply head
- **THEN** every other parameter equals B64's and the reply head's final layer weights are all zero
