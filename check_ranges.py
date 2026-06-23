import numpy as np

X_train = np.load('X_train.npy')

with open('feature_names.txt', 'r') as f:
    feature_names = [f.strip() for f in f.read().strip().split(',')]

print(f"{'Feature':<25} {'Min':>15} {'Max':>15} {'Mean':>15}")
print("-" * 72)
for i, name in enumerate(feature_names):
    col = X_train[:, i]
    print(f"{name:<25} {col.min():>15.2f} {col.max():>15.2f} {col.mean():>15.2f}")