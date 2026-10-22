## ADDED Requirements

### Requirement: GroupNorm variant
With `norm="group"`, every BatchNorm layer of the network SHALL be replaced by GroupNorm with min(32, channels) groups,
where `channels` is the layer's channel count, and the same affine parameters. With the default `norm="batch"` the
network SHALL be unchanged. A saved network SHALL be rebuilt with the norm it was trained with, read off the checkpoint:
BatchNorm layers save running statistics and GroupNorm layers do not.

#### Scenario: Output independent of the batch
- **WHEN** a GroupNorm network evaluates a position alone and the same position inside a batch of 64 random positions,
  in train mode and in eval mode
- **THEN** the four policy and value outputs for that position are equal (to 1e-5)

#### Scenario: Old checkpoints
- **WHEN** a BatchNorm checkpoint (e.g. B128) is loaded
- **THEN** it is rebuilt with BatchNorm and its outputs are unchanged

#### Scenario: Narrow layers
- **WHEN** a GroupNorm network is built
- **THEN** the value head's 1-channel norm uses 1 group, and the 32-channel policy-head norm uses 32 groups
