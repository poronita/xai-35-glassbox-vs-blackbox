# Do you need the black box?

**Question:** How much accuracy does a readable model give up?

## Result

![result](figure.png)

| data | model | accuracy | spread |
|---|---|---|---|
| cancer | depth 3 tree | 0.905 | 0.0309 |
| cancer | logistic | 0.9824 | 0.0097 |
| cancer | random forest | 0.9631 | 0.017 |
| cancer | boosting | 0.9666 | 0.0118 |
| wine | depth 3 tree | 0.9098 | 0.0573 |
| wine | logistic | 0.9833 | 0.0222 |
| wine | random forest | 0.983 | 0.0228 |
| wine | boosting | 0.9717 | 0.0181 |
| digits | depth 3 tree | 0.4719 | 0.0203 |
| digits | logistic | 0.9649 | 0.0084 |
| digits | random forest | 0.9772 | 0.0057 |
| digits | boosting | 0.9727 | 0.0048 |

On the cancer and wine data logistic regression matches or beats the ensembles.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Five folds on small datasets. Differences smaller than the spread mean little.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
