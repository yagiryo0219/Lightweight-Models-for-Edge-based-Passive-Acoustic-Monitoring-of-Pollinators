import numpy as np
import pandas as pd
import torch
import os
import time
import random
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score
import gc
import librosa
from gnezdilnice_train import performance_metrics_class, stratified_sample_to_total, subset_dataset_dict

# Import existing modules
import gnezdilnice_plotters
import gnezdilnice_dataloader
import gnezdilnice_utils
import gnezdilnice_common
import gnezdilnice_ml_models
from gnezdilnice_train import performance_metrics_class  # Use existing performance class


def extract_statistical_features(spectrogram):
    """
    Extract statistical features from mel-spectrogram
    
    Parameters:
    - spectrogram: 2D numpy array (frequency x time)
    
    Returns:
    - feature_vector: 1D numpy array (statistical features)
    """
    # Mel-spectrogram (frequency x time)
    mel_spec = spectrogram
    
    # Calculate Δ (first-order difference)
    delta = librosa.feature.delta(mel_spec, order=1)
    
    # Calculate Δ² (second-order difference)
    delta2 = librosa.feature.delta(mel_spec, order=2)
    
    # Calculate statistics along time axis for each feature
    features = []
    
    # Mel-spectrogram statistics
    mel_mean = np.mean(mel_spec, axis=1)  # Average along time axis
    mel_std = np.std(mel_spec, axis=1)    # Standard deviation along time axis
    features.extend(mel_mean)
    features.extend(mel_std)
    
    # Δ (first-order difference) statistics
    delta_mean = np.mean(delta, axis=1)
    delta_std = np.std(delta, axis=1)
    features.extend(delta_mean)
    features.extend(delta_std)
    
    # Δ² (second-order difference) statistics
    delta2_mean = np.mean(delta2, axis=1)
    delta2_std = np.std(delta2, axis=1)
    features.extend(delta2_mean)
    features.extend(delta2_std)
    
    return np.array(features)


def extract_features_from_loader(data_loader, preserve_order=True):
    """
    Extract statistical features from mel-spectrograms via data loader
    
    Calculate time-direction statistics (mean/std) for mel-spectrogram + Δ + Δ²,
    and summarize to clip-level feature vectors
    """
    X, y = [], []
    buzztype_list, wav_list, segment_list, location_list = [], [], [], []
    
    print("Extracting statistical features from spectrograms...")
    
    # Important: Get data with same seed and same order as deep learning
    for batch_idx, (data, target, buzztype, wav, segment, location) in enumerate(data_loader):
        if batch_idx % 50 == 0:
            print(f"  Processing batch {batch_idx+1}/{len(data_loader)}")
            
        for i in range(data.shape[0]):
            # Get spectrogram (frequency x time)
            spectrogram = data[i].squeeze().numpy()
            
            # Extract statistical features
            feature_vector = extract_statistical_features(spectrogram)
            
            X.append(feature_vector)
            y.append(target[i].item())
            buzztype_list.append(buzztype[i])
            wav_list.append(wav[i])
            segment_list.append(segment[i])
            location_list.append(location[i])
    
    X = np.array(X)
    print(f"Statistical feature extraction completed.")
    print(f"Original spectrogram shape: {spectrogram.shape}")
    print(f"Statistical feature vector shape: {X.shape}")
    print(f"Feature vector dimensions: {X.shape[1]} (mel_mean: {spectrogram.shape[0]}, mel_std: {spectrogram.shape[0]}, delta_mean: {spectrogram.shape[0]}, delta_std: {spectrogram.shape[0]}, delta2_mean: {spectrogram.shape[0]}, delta2_std: {spectrogram.shape[0]})")
    
    return (X, np.array(y), 
            np.array(buzztype_list), np.array(wav_list), 
            np.array(segment_list), np.array(location_list))


def calculate_ml_metrics(y_true, y_pred, y_pred_proba):
    """Calculate same metrics as existing evaluate_model_accuracy function"""
    acc_network = accuracy_score(y_true, y_pred) * 100
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    specificity = tn / (tn+fp) * 100
    sensitivity = tp / (tp+fn) * 100
    
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    rocauc = roc_auc_score(y_true, y_pred_proba[:, 1])
    auprc = average_precision_score(y_true, y_pred_proba[:, 1])

    return {
        'accuracy': acc_network,
        'loss': 0.0,  # No loss for ML models
        'specificity': specificity,
        'sensitivity': sensitivity,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'rocauc': rocauc,
        'auprc': auprc
    }


def calculate_ml_model_parameters(model, model_name, n_features):
    """Calculate number of parameters for machine learning model"""
    try:
        if model_name.startswith('svm'):
            # SVM: number of support vectors + bias
            if hasattr(model, 'support_vectors_'):
                return len(model.support_vectors_) + 1
            else:
                return n_features + 1  # Approximate
        
        elif model_name == 'random_forest':
            # Random Forest: number of trees × average nodes per tree (approximate)
            n_estimators = model.n_estimators
            avg_nodes_per_tree = 50  # Approximate value
            return n_estimators * avg_nodes_per_tree
        
        elif model_name == 'xgboost':
            # XGBoost: number of boosters × number of features (approximate)
            if hasattr(model, 'n_estimators'):
                return model.n_estimators * n_features
            else:
                return 100 * n_features  # Default value
        
        elif model_name == 'logistic_regression':
            # Logistic Regression: number of features + bias
            return n_features + 1
        
        elif model_name == 'knn':
            # k-NN: number of training data (stores all data)
            if hasattr(model, 'n_samples_fit_'):
                return model.n_samples_fit_
            else:
                return n_features  # Fallback
        
        else:
            return n_features  # Default
            
    except Exception as e:
        print(f"Warning: Could not calculate parameters for {model_name}: {e}")
        return n_features


def get_ml_model_size(model, model_name, n_features):
    """Calculate size and parameter count of machine learning model"""
    import tempfile
    
    # Calculate model size (save to temporary file and measure)
    with tempfile.NamedTemporaryFile(delete=True) as tmp_file:
        with open(tmp_file.name, 'wb') as f:
            pickle.dump(model, f)
        size_mb = os.path.getsize(tmp_file.name) / (1024)
    
    # Calculate parameter count
    num_params = calculate_ml_model_parameters(model, model_name, n_features)
    
    return size_mb, num_params


def evaluate_ml_model(model, test_loader, device, use_cpu=False, result_storage=None, **kwargs):
    """Unified evaluation function for ML models (for integration with generic evaluation)"""
    X_test, y_test, _, _, _, _ = extract_features_from_loader(test_loader)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    metrics = calculate_ml_metrics(y_test, y_pred, y_pred_proba)
    
    if result_storage is not None:
        result_storage.update(metrics)


def train_ml_model(args, datasets, device):
    """Main training function for machine learning models"""
    gnezdilnice_common.print_training_header(args, "ML MODEL")
    
    # Apply same seed settings as deep learning
    gnezdilnice_common.setup_seeds(args)
    
    RESULTS_ARGS = gnezdilnice_utils.check_folder(gnezdilnice_utils.results_dir(args))
    
    # Initialize train and test data loaders
    use_lodo = getattr(args, "dataset_lodo", False)
    print(f'use_lodo: {use_lodo}')
    # print(f'datasets: {datasets}')
    if use_lodo and isinstance(datasets, list) and len(datasets) >= 1:
        print("Using LODO approach"*10)
        rng = random.Random(args.seed_fix)
        total_sizes = [len(ds['label']) for ds in datasets]
        min_total = min(total_sizes)

        balanced_datasets = []
        for ds in datasets:
            labels = ds['label']
            chosen = stratified_sample_to_total(labels, min_total, rng)
            balanced_datasets.append(subset_dataset_dict(ds, chosen))

        data_loader = gnezdilnice_dataloader.dataloader_gnezdilnice(
            args, balanced_datasets, dataset_names=args.dataset if isinstance(datasets, list) else None
        )
    else:
        data_loader = gnezdilnice_dataloader.dataloader_gnezdilnice(
            args, datasets, dataset_names=args.dataset if isinstance(datasets, list) else None
        )
    
    # Initialize data loader (same as deep learning)
    train_loader = data_loader.run(mode='train')
    test_loader = data_loader.run(mode='test')
    
    # Initialize individual test loaders for multiple datasets
    individual_test_loaders = gnezdilnice_common.prepare_individual_dataset_loaders(test_loader, datasets, args)

    # Initialize cross-dataset loaders if specified
    cross_test_loaders = gnezdilnice_common.prepare_cross_dataset_loaders(args)

    # Display dataset information (same format as deep learning)
    gnezdilnice_common.print_dataset_statistics(train_loader, test_loader)
    
    print('Extracting features from training data...')
    X_train, y_train, _, _, _, _ = extract_features_from_loader(train_loader)
    print(f'Training features shape: {X_train.shape}')
    
    if args.split != 'alltrain':
        print('Extracting features from test data...')
        X_test, y_test, _, _, _, _ = extract_features_from_loader(test_loader)
        print(f'Test features shape: {X_test.shape}')
    
    model = gnezdilnice_ml_models.MLModelFactory.create_model(args.model, random_state=args.seed_fix)
    print(f'Initialized ML model: {args.model}')
    
    performance = performance_metrics_class()
    
    print('->Training START<-')
    time_start = time.time()
    
    model.fit(X_train, y_train)
    
    time_end = time.time()
    training_time = time_end - time_start
    print(f'Training completed in {training_time:.2f} seconds')
    
    # Evaluation (only when test data is available)
    if args.split != 'alltrain':
        print('Evaluating model...')
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        metrics = calculate_ml_metrics(y_test, y_pred, y_pred_proba)
        
        performance.add('epochs', 1)  # ML model trains for 1 epoch
        performance.add('steps', 1)
        performance.add('times', training_time)
        performance.add('train_loss', 0.0)  # No training loss for ML models
        performance.add('train_accuracy', 0.0)  # 0 for simplification
        performance.add('test_accuracy', metrics['accuracy'])
        performance.add('test_loss', metrics['loss'])
        performance.add('test_specificity', metrics['specificity'])
        performance.add('test_sensitivity', metrics['sensitivity'])
        performance.add('test_f1', metrics['f1'])
        performance.add('test_precision', metrics['precision'])
        performance.add('test_recall', metrics['recall'])
        performance.add('test_rocauc', metrics['rocauc'])
        
        print(f'\tTest accuracy: {metrics["accuracy"]:.2f}%')
        print(f'\tTest specificity: {metrics["specificity"]:.2f}%')
        print(f'\tTest sensitivity: {metrics["sensitivity"]:.2f}%')
        print(f'\tTest F1: {metrics["f1"]:.4f}')
        print(f'\tTest ROC-AUC: {metrics["rocauc"]:.4f}')
        
        trained_metrics = {
            'accuracy': metrics['accuracy'],
            'loss': metrics['loss'],
            'specificity': metrics['specificity'],
            'sensitivity': metrics['sensitivity'],
            'f1': metrics['f1'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'rocauc': metrics['rocauc']
        }
        
        model_size_mb, model_params = get_ml_model_size(model, args.model, X_train.shape[1])
        print(f'\tModel size: {model_size_mb:.2f} MB')
        print(f'\tModel parameters: {model_params}')
        
        performance.add_model_result('original', trained_metrics, model_size_mb, model_params)
        
        gnezdilnice_plotters.plot_train_test_acc([0], performance.dict['test_accuracy'], performance.dict['steps'], RESULTS_ARGS)
        gnezdilnice_plotters.plot_train_test_loss([0], performance.dict['test_loss'], performance.dict['steps'], RESULTS_ARGS)
    
    # Individual dataset evaluation and cross-dataset evaluation
    gnezdilnice_utils.evaluate_all_datasets(
        model, individual_test_loaders, cross_test_loaders, device, evaluate_ml_model,
        performance, 'original'
    )
        

    # Export to CSV
    gnezdilnice_utils.export_final_results_to_csv(performance, args, RESULTS_ARGS)
    
    # Save performance dictionary
    DICT = os.path.join(RESULTS_ARGS, f'performance.pkl')
    gnezdilnice_utils.save_dict(performance.dict, DICT)
    
    # Save model
    MODEL_PATH = os.path.join(RESULTS_ARGS, 'model.pkl')
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f'Model saved to: {MODEL_PATH}')

    print('Finished ML Training')
    
    del model, X_train, y_train
    if args.split != 'alltrain':
        del X_test, y_test
    gc.collect()
    
    return
