# Solutions: returns, value and advantage

Each block replaces the TASK cell of the same name.

## discounted_returns

```python
def discounted_returns(rewards, bootstrap, gamma):
    R = bootstrap
    out = [None] * len(rewards)
    for i in reversed(range(len(rewards))):
        R = rewards[i] + gamma * R
        out[i] = R
    return out

MY_HAND_ANSWER = [15.62329, 14.771, 12.9]
```

## gae

```python
def gae_single(rewards, values, bootstrap, gamma, lam):
    A, next_value = 0.0, bootstrap
    out = [None] * len(rewards)
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * next_value - values[i]
        A = delta + gamma * lam * A
        out[i] = A
        next_value = values[i]
    return out

MY_A2_LAMBDA0 = 3 + 0.99 * 10 - 0.5
```

## lambda_credit

```python
def credit(gamma, lam, k):
    return (gamma * lam) ** k

MY_CREDIT_095 = (0.99 * 0.95) ** 10
MY_CREDIT_1 = 0.99 ** 10
```

## trace

```python
V = [0.2, 0.1, -0.5]
G = 0.99
MY_A_LOST = [G**3 * -2 - 0.2, G**2 * -2 - 0.1, G * -2 + 0.5]      # -2.141, -2.060, -1.480
MY_A_WON = [G**3 * 2 - 0.2, G**2 * 2 - 0.1, G * 2 + 0.5]          #  1.741,  1.860,  2.480
MY_A_LAM0 = [G * 0.1 - 0.2, G * -0.5 - 0.1, G * -2 + 0.5]         # -0.101, -0.595, -1.480
MY_GIFT_REWARDED = True
```

## lambda

```python
V = [0.4, 0.6]
MY_A_LAM1 = [0.99**2 * 2 - 0.4, 0.99 * 2 - 0.6]                                  # 1.560, 1.380
MY_A_LAM095 = [0.99 * 0.6 - 0.4 + 0.99 * 0.95 * (0.99 * 2 - 0.6), 0.99 * 2 - 0.6]  # 1.492, 1.380
MY_EV_PLAIN4 = 0.610
MY_EV_L95 = 0.716
MY_EV_MEANS_BETTER = False       # the lambda-0.95 target contains V's own guesses
```
