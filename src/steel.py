"""Extração de textura e classificação de defeitos NEU-CLS."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

CLASSES = {'cr': 'Fissuração', 'in': 'Inclusão', 'pa': 'Mancha',
           'ps': 'Superfície com cavidades', 'rs': 'Carepa de laminação', 'sc': 'Risco'}
ALIASES = {'crazing':'cr', 'inclusion':'in', 'patches':'pa', 'pitted_surface':'ps',
           'rolled-in_scale':'rs', 'rolled_in_scale':'rs', 'scratches':'sc'}
SEED = 42

def read_gray(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('L').resize((200, 200), Image.Resampling.BILINEAR))

def describe(gray):
    lbp = local_binary_pattern(gray, 24, 3, method='uniform')
    hist = np.histogram(lbp, bins=np.arange(27))[0].astype(float)
    hist /= hist.sum()
    matrix = graycomatrix(gray // 8, distances=[1, 2, 4],
                         angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                         levels=32, symmetric=True, normed=True)
    glcm = []
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        values = graycoprops(matrix, prop)
        glcm.extend([values.mean(), values.std()])
    return hist, np.array(glcm)

def index_data(root):
    rows = []
    for path in sorted(Path(root).rglob('*')):
        if path.suffix.lower() not in {'.bmp', '.jpg', '.jpeg', '.png'}:
            continue
        stem = path.stem.lower()
        label = stem.split('_')[0]
        for name, short in ALIASES.items():
            if stem.startswith(name) or path.parent.name.lower() == name:
                label = short
        if label not in CLASSES:
            raise ValueError(f'Classe não reconhecida: {path}')
        with Image.open(path) as im:
            gray = im.convert('L')
            digest = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
        rows.append({'path':str(path), 'file':str(path.relative_to(root)), 'label':label, 'sha256_pixels':digest})
    df = pd.DataFrame(rows)
    if len(df) != 1800 or df.label.value_counts().to_dict() != {k:300 for k in CLASSES}:
        raise ValueError(f'Esperada NEU-CLS original (1800 imagens, 300/classe). Encontrado: {len(df)}')
    if df.groupby('sha256_pixels').label.nunique().max() > 1:
        raise ValueError('Imagens idênticas têm rótulos conflitantes.')
    return df

def experiment(df, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    duplicates = df[df.duplicated('sha256_pixels', keep=False)]
    duplicates.drop(columns='path').to_csv(output/'duplicatas.csv', index=False)
    df = df.drop_duplicates('sha256_pixels').reset_index(drop=True)
    train, test = train_test_split(np.arange(len(df)), test_size=.2, random_state=SEED, stratify=df.label)
    assert set(df.iloc[train].sha256_pixels).isdisjoint(df.iloc[test].sha256_pixels)
    df['split'] = 'treino'; df.loc[test, 'split'] = 'teste'
    df.drop(columns='path').to_csv(output/'particoes.csv', index=False)
    start = time.perf_counter()
    features = [describe(read_gray(p)) for p in df.path]
    matrices = {'LBP':np.stack([x[0] for x in features]), 'GLCM':np.stack([x[1] for x in features])}
    matrices['LBP+GLCM'] = np.hstack([matrices['LBP'], matrices['GLCM']])
    extraction_seconds = time.perf_counter() - start
    y = df.label.to_numpy(); rows = []; fitted = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for name, X in matrices.items():
        start = time.perf_counter()
        search = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel='rbf')),
            {'svc__C':[1, 10, 100], 'svc__gamma':['scale', .01, .1]},
            cv=cv, scoring='f1_macro', n_jobs=2, return_train_score=False)
        search.fit(X[train], y[train])
        pd.DataFrame(search.cv_results_).to_csv(output/f'validacao_{name.replace("+", "_")}.csv', index=False)
        rows.append({'descritor':name, 'f1_macro_cv':search.best_score_,
                     'desvio_cv':search.cv_results_['std_test_score'][search.best_index_],
                     'parametros':str(search.best_params_), 'segundos_ajuste':time.perf_counter()-start})
        fitted[name] = search.best_estimator_
    comparison = pd.DataFrame(rows).sort_values('f1_macro_cv', ascending=False)
    comparison.to_csv(output/'comparacao_validacao.csv', index=False)
    winner = comparison.iloc[0].descritor
    pred = fitted[winner].predict(matrices[winner][test])
    labels = sorted(CLASSES)
    report = classification_report(y[test], pred, labels=labels, target_names=[CLASSES[k] for k in labels], output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(output/'metricas_teste.csv')
    cm = confusion_matrix(y[test], pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(output/'matriz_confusao.csv')
    predictions = df.iloc[test][['file','label']].copy(); predictions['predicao'] = pred
    predictions.to_csv(output/'predicoes_teste.csv', index=False)
    summary = {'selecionado':winner, 'seed':SEED, 'treino':len(train), 'teste':len(test),
               'duplicatas_removidas':len(duplicates)-duplicates.sha256_pixels.nunique(),
               'accuracy':accuracy_score(y[test], pred), 'f1_macro':f1_score(y[test], pred, average='macro'),
               'extracao_segundos':extraction_seconds}
    (output/'resumo.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return df, fitted[winner], winner, comparison, cm, summary

def predict_image(path, model, descriptor):
    lbp, glcm = describe(read_gray(path))
    vector = {'LBP':lbp, 'GLCM':glcm, 'LBP+GLCM':np.r_[lbp,glcm]}[descriptor]
    return model.predict(vector.reshape(1,-1))[0]
