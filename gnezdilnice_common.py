import numpy as np
import torch
import os
import time
import random
import copy
import gnezdilnice_utils
import gnezdilnice_dataloader


def setup_seeds(args):
    """Unified seed setup process"""
    args.seed_fix = 4
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed_fix)
    torch.cuda.manual_seed_all(args.seed_fix)
    random.seed(args.seed_fix)
    np.random.seed(args.seed_fix)
    os.environ["PYTHONHASHSEED"] = str(args.seed_fix)


def print_dataset_statistics(train_loader, test_loader):
    """Unified dataset statistics display"""
    # Train data statistics
    print(f'\ttrain data size:')
    print(f'\t\twavs: {len(list(set(train_loader.dataset.wav_train)))}')
    wavs_label = [0]*2
    wavs_flat = []
    segments_label = [0]*2
    for i, (wav, label) in enumerate(zip(train_loader.dataset.wav_train, train_loader.dataset.label_train)):
        segments_label[label] += 1
        if wav not in wavs_flat:
            wavs_label[label] += 1
            wavs_flat.append(wav)
    print(f'\t\tsegments: {len(train_loader.dataset)}')
    for i, count in enumerate(segments_label):
        print(f'\t\t\tlabel {i} :', count)
    
    # Test data statistics
    print(f'\ttest data size:')  
    print(f'\t\twavs: {len(list(set(test_loader.dataset.wav_test)))}')
    wavs_label = [0]*2
    wavs_flat = []
    segments_label = [0]*2
    for i, (wav, label) in enumerate(zip(test_loader.dataset.wav_test, test_loader.dataset.label_test)):
        segments_label[label] += 1
        if wav not in wavs_flat:
            wavs_label[label] += 1
            wavs_flat.append(wav)
    print(f'\t\tsegments: {len(test_loader.dataset)}')
    for i, count in enumerate(segments_label):
        print(f'\t\t\tlabel {i} :', count)


def prepare_individual_dataset_loaders(test_loader, datasets, args):
    """Unified preparation of individual dataset loaders"""
    individual_test_loaders = {}
    if isinstance(datasets, list) and len(datasets) > 1 and args.split != 'alltrain':
        individual_test_loaders = gnezdilnice_utils.split_test_loader_by_dataset(test_loader, args.dataset)
        print(f'\tIndividual dataset loaders created for: {list(individual_test_loaders.keys())}')
    return individual_test_loaders


def prepare_cross_dataset_loaders(args):
    """Unified preparation of cross-dataset loaders"""
    cross_test_loaders = {}
    if getattr(args, 'cross_test_loaders_override', None) is not None:
        return args.cross_test_loaders_override
    if args.cross_dataset:
        # Support for multiple cross-datasets
        cross_datasets = args.cross_dataset if isinstance(args.cross_dataset, list) else [args.cross_dataset]
        print(f'\tCross-dataset evaluation: {cross_datasets}')
        
        for dataset_name in cross_datasets:
            try:
                CROSS_DATASET = os.path.join(args.DATA, f'{dataset_name}.dat')
                cross_dataset = gnezdilnice_utils.file2dict(CROSS_DATASET)
                
                # Prepare arguments for cross-dataset (use all data)
                cross_args = copy.deepcopy(args)
                cross_args.split = 'alltest'
                
                cross_data_loader = gnezdilnice_dataloader.dataloader_gnezdilnice(cross_args, cross_dataset)
                cross_test_loaders[dataset_name] = cross_data_loader.run(mode='test')
                print(f'\t{dataset_name} evaluation size (full dataset): {len(cross_test_loaders[dataset_name].dataset)} segments')
            except Exception as e:
                raise ValueError(f"Failed to load cross-dataset {dataset_name}: {e}")
    
    return cross_test_loaders


def record_final_results(performance, model, metrics, stage_name, model_size_mb, model_params):
    """Unified recording of final results"""
    performance.add_model_result(stage_name, metrics, model_size_mb, model_params)


def export_results_if_needed(performance, args, results_dir, cross_test_loaders=None):
    """Unified CSV output processing"""
    if not (args.split == 'alltrain' and (not cross_test_loaders)):  # Only when test data exists
        gnezdilnice_utils.export_final_results_to_csv(performance, args, results_dir)


def evaluate_cross_datasets_unified(model, cross_test_loaders, device, criterion, performance, stage_name, use_cpu=False):
    """Unified cross-dataset evaluation"""
    if cross_test_loaders:
        gnezdilnice_utils.evaluate_cross_datasets_generic(model, cross_test_loaders, device, criterion, performance, stage_name, use_cpu)


def evaluate_individual_datasets_unified(model, individual_test_loaders, device, criterion, performance, stage_name, use_cpu=False):
    """Unified individual dataset evaluation"""
    if individual_test_loaders:
        gnezdilnice_utils.evaluate_individual_datasets_generic(model, individual_test_loaders, device, criterion, performance, stage_name, use_cpu)


def print_training_header(args, model_type="MODEL"):
    """Unified header display at training start"""
    print(f'TRAINING {model_type} {args.model}')
    print(f'\tDataset: {args.dataset}')
    print(f'\tMethod: {args.method}')
    print(f'\tSplit: {args.split}')
    print(f'\tInclude faint: {args.faint}')
    print(f'\tInclude high: {args.high}')
    print(f'\tSeed(data): {args.seed_data}')


def save_performance_dict(performance, results_dir):
    """Unified performance dictionary saving"""
    DICT = os.path.join(results_dir, f'performance.pkl')
    gnezdilnice_utils.save_dict(performance.dict, DICT)
