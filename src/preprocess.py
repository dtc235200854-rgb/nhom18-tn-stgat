import numpy as np

def standardize(train, other):
    mean=train.mean(axis=(0,1),keepdims=True)
    std=train.std(axis=(0,1),keepdims=True).clip(1e-6)
    return (train-mean)/std,(other-mean)/std
