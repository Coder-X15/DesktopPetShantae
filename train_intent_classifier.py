from gensim.models import KeyedVectors
import numpy as np
from utils import preprocess
import pandas as pd
import os
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.neural_network import MLPClassifier # we'll use an MLP Classifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GridSearchCV
import tqdm
import joblib

# declaring some globals here
wv = KeyedVectors.load(os.path.join(Path(__file__).resolve().parent, 'vectors.wordvectors'))
TRAIN_PATH = os.path.join(Path(__file__).resolve().parent, 'datasets/', 'intents.csv')
DEFAULT_TEXT_LABEL='text'
DEFAULT_INTENT_LABEL='intent'
EMBEDDING_SIZE=50 # default embedding size

# we'll fit the LabelEncoder on the parent dataset's `intent` column
labenc = LabelEncoder()
_ = pd.read_csv(os.path.join(Path(__file__).resolve().parent, 'datasets/', 'intents.csv'))
labenc = labenc.fit(_['intent'])

def sentence_embedding(sentence : str) -> np.ndarray:
    ''' generates sentence embeddings '''
    tokens = preprocess(sentence)
    result = np.zeros((EMBEDDING_SIZE,))
    counter = 0
    for token in tokens:
        value = np.pi/2**(counter//2)
        if counter % 2 == 0:
            value =np.sin(value)
        else:
            value =np.cos(value)
        offset =np.full((EMBEDDING_SIZE,), value)
        try:
            result = np.vstack([result, offset * (-1)**counter + wv[token]])
        except:
            result = np.vstack([result, offset * (-1)**counter])
    return result.sum(axis=0)

def generate_datasets(dataset_path : str) -> tuple[np.ndarray, np.ndarray]:
    ''' construct the vector dataset for training and return as X, y '''
    df = pd.read_csv(dataset_path)
    df[DEFAULT_INTENT_LABEL] = labenc.transform(df[DEFAULT_INTENT_LABEL])
    df_groups = dict(list(df.groupby(by='split')))
    result = []
    # splits will be train, val and test
    for split in ['train', 'val', 'test']:
        embd = np.array([sentence_embedding(x) for x in tqdm.tqdm(df_groups[split][DEFAULT_TEXT_LABEL])])
        result += [embd, df_groups[split][DEFAULT_INTENT_LABEL].to_numpy()]
    return result


def main() -> None:

    print("Loading dataset: ", end=" ")
    trainX, trainy, valX, valy, testX, testy = generate_datasets(TRAIN_PATH)

    # construct the search grid
    search_grid = {
        'hidden_layer_sizes' : [(50, 50)], 
        'learning_rate_init':[0.0005, 0.001, 0.007, 0.01],
        'random_state' : [42, 100],
        'learning_rate' : ['adaptive', 'constant']
    }

    # declare the model
    mlp = GridSearchCV(
        estimator=MLPClassifier(max_iter=3000),
        param_grid=search_grid,
        scoring='f1_macro', # ,'balanced_accuracy'
        n_jobs=-1,
        refit=False
    )

    # train
    mlp.fit(trainX, trainy)

    # best fit model params
    best_params= mlp.best_params_
    print("Best fit model has params:", best_params)

    # replace mlp with best estimator
    mlp = MLPClassifier(
        hidden_layer_sizes=best_params['hidden_layer_sizes'],
        solver='adam',
        learning_rate=best_params['learning_rate'],
        learning_rate_init=best_params['learning_rate_init'],
        random_state=best_params['random_state'], max_iter=3000
    )

    mlp.fit(trainX, trainy)

    # check training results on validation set
    print("Training done. Report on validation set: \n==================")
    pred = mlp.predict(valX)
    print(classification_report(valy, pred))

    # print test accuracy
    pred = mlp.predict(testX)
    print(f"Test accuracy: %.2f"%(accuracy_score(testy, pred)))

    joblib.dump(mlp, 'mlp.joblib') # save the model

    

if __name__ == "__main__":
    print(labenc.classes_) # the classes will be printed in the order of their assignment
    main()


