import io
import pickle
import zlib
import tempfile
import torch
import os

def check_folder(save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    return save_dir
    
def save_dict(di_, filename_):
    with open(filename_, 'wb') as f:
        pickle.dump(di_, f)

def load_dict(filename_):
    with open(filename_, 'rb') as f:
        ret_di = pickle.load(f)
    return ret_di

def timer(start,end):
    hours, rem = divmod(end-start, 3600)
    minutes, seconds = divmod(rem, 60)
    return "{:0>2}:{:0>2}:{:05.2f}".format(int(hours),int(minutes),seconds)

def experiment_already_done(args):
    RESULTS_ARGS = results_dir(args)
    MODEL_PTH = os.path.join(RESULTS_ARGS, 'model.pth')
    MODEL_PKL = os.path.join(RESULTS_ARGS, 'model.pkl')  # For ML models
    if os.path.exists(MODEL_PTH) or os.path.exists(MODEL_PKL):
        return True
    else:
        return False

def file2dict(DATASET):
    with open(DATASET, 'rb') as fd:
        zbytes = fd.read()
    # decompress bytes
    bytes = zlib.decompress(zbytes)
    return pickle.loads(bytes)
	
def read_pkl_acc(RESULTS_ARGS):
    DICT = os.path.join(RESULTS_ARGS, 'accuracy.pkl')
    acc_dict = load_dict(DICT)
    acc_test = acc_dict['test']
    acc_train = acc_dict['train']
    return acc_test, acc_train

def read_pkl_perf(RESULTS_ARGS):
    DICT = os.path.join(RESULTS_ARGS, 'performance.pkl')
    dict = load_dict(DICT)
    return dict
	
def shorten_dataset_name(dataset_name):
    """Convert dataset name to abbreviated form"""
    if isinstance(dataset_name, str):
        return dataset_name.split('_')[0]
    elif isinstance(dataset_name, list):
        return '_'.join([name.split('_')[0] for name in dataset_name])
    return dataset_name
 
def results_dir(args):
    # Create base directory name with parameters other than seed
    # Handle threshold: if multiple thresholds, use 'multi' marker
    if isinstance(args.threshold, list) and len(args.threshold) > 1:
        threshold_str = f'{args.threshold[0]}_{args.threshold[-1]}'
    elif isinstance(args.threshold, list):
        threshold_str = str(args.threshold[0])
    else:
        threshold_str = str(args.threshold)
    
    # Add width_mult to directory name only if it's not 1.0 (for mobilenetv2)
    width_mult_str = ''
    if hasattr(args, 'width_mult') and args.width_mult != 1.0:
        width_mult_str = f'_width={args.width_mult}'
    
    base_dir_name = '{0}_{1}_{2}{16}_cross={3}_split={4}_fnt={5}_high={6}_epochs={7}_bs={8}_sched={9}_lrmax={10}_quantize={11}_pruning={12}_kd={13}_thres_{14}_weights_{15}'.format(
                    shorten_dataset_name(args.dataset),
                    args.model,
                    args.method,
                    shorten_dataset_name(args.cross_dataset) if args.cross_dataset else 'None',
                    args.split,
                    args.faint,
                    args.high,
                    args.num_epochs,
                    args.batch_size,
                    args.use_sched,
                    args.lr_max,
                    args.quantize,
                    args.pruning_ratio + args.finetune_epochs if args.pruning else False,
                    args.kd,
                    threshold_str,
                    '_'.join(map(str, args.class_weights)),
                    width_mult_str
                    )
    
    base_dir = os.path.join(args.RESULTS, base_dir_name)
    seed_subdir = os.path.join(base_dir, f'seed_data_{args.seed_data}')
    
    os.makedirs(seed_subdir, exist_ok=True)
    
    return seed_subdir

def export_final_results_to_csv(performance, args, results_dir):
    """Export final results to CSV file (both main and cross datasets)
    
    Supports multiple thresholds per stage. Structure:
    performance.dict['model_optimization']['stage']['threshold_X.XX'] = metrics
    """
    import pandas as pd
    
    results_data = []
    
    # Collect results for each stage
    stages_order = ['teacher', 'original', 'student_kd', 'pruned', 'finetuned', 'quantized', 'pruned_quantized']
    
    for stage in stages_order:
        if stage in performance.dict['model_optimization']:
            stage_data = performance.dict['model_optimization'][stage]
            
            # Check if stage_data contains threshold results (nested structure)
            if isinstance(stage_data, dict) and any(key.startswith('threshold_') for key in stage_data.keys()):
                # Multiple thresholds case: stage_data = {'threshold_0.15': {...}, 'threshold_0.3': {...}}
                for threshold_key, metrics in stage_data.items():
                    if threshold_key.startswith('threshold_'):
                        threshold_value = threshold_key.replace('threshold_', '')
                        row_data = {
                            'stage': stage,
                            'model_type': get_model_type_name(stage, args),
                            'threshold': threshold_value,
                            'accuracy': metrics.get('accuracy', 0.0),
                            'loss': metrics.get('loss', 0.0),
                            'specificity': metrics.get('specificity', 0.0),
                            'sensitivity': metrics.get('sensitivity', 0.0),
                            'f1': metrics.get('f1', 0.0),
                            'precision': metrics.get('precision', 0.0),
                            'recall': metrics.get('recall', 0.0),
                            'rocauc': metrics.get('rocauc', 0.0)
                        }
                        
                        # Add size information if available
                        if stage in performance.dict['model_sizes']:
                            size_info = performance.dict['model_sizes'][stage]
                            row_data['size_mb'] = size_info['size_mb']
                            row_data['num_params'] = size_info['num_params']
                        else:
                            row_data['size_mb'] = 0.0
                            row_data['num_params'] = 0
                        
                        results_data.append(row_data)
            else:
                # Single threshold case (backward compatible): stage_data = {'accuracy': ..., 'loss': ...}
                metrics = stage_data
                row_data = {
                    'stage': stage,
                    'model_type': get_model_type_name(stage, args),
                    'threshold': str(args.threshold[0]) if isinstance(args.threshold, list) else str(args.threshold),
                    'accuracy': metrics.get('accuracy', 0.0),
                    'loss': metrics.get('loss', 0.0),
                    'specificity': metrics.get('specificity', 0.0),
                    'sensitivity': metrics.get('sensitivity', 0.0),
                    'f1': metrics.get('f1', 0.0),
                    'precision': metrics.get('precision', 0.0),
                    'recall': metrics.get('recall', 0.0),
                    'rocauc': metrics.get('rocauc', 0.0)
                }
                
                # Add size information if available
                if stage in performance.dict['model_sizes']:
                    size_info = performance.dict['model_sizes'][stage]
                    row_data['size_mb'] = size_info['size_mb']
                    row_data['num_params'] = size_info['num_params']
                else:
                    row_data['size_mb'] = 0.0
                    row_data['num_params'] = 0
                
                results_data.append(row_data)
    
    # CSV output for main dataset results
    if results_data:
        df = pd.DataFrame(results_data)
        csv_path = os.path.join(results_dir, 'model_optimization_results.csv')
        df.to_csv(csv_path, index=False)
        print(f"Results exported to CSV: {csv_path}")
    else:
        print("No optimization results to export")
        csv_path = None
    
    # CSV output for cross-dataset results (supports multiple datasets)
    cross_csv_path = None
    if 'cross_dataset_results' in performance.dict and performance.dict['cross_dataset_results'] and args.cross_dataset:
        cross_results_data = []
        
        # Support for multiple cross-datasets
        cross_datasets = args.cross_dataset if isinstance(args.cross_dataset, list) else [args.cross_dataset]
        training_dataset = args.dataset if isinstance(args.dataset, str) else '_'.join(args.dataset)
        
        for dataset_name in cross_datasets:
            if dataset_name in performance.dict['cross_dataset_results']:
                dataset_results = performance.dict['cross_dataset_results'][dataset_name]
                
                for stage in stages_order:
                    if stage in dataset_results:
                        stage_metrics = dataset_results[stage]
                        
                        # Check if stage_metrics contains threshold results (nested structure)
                        if isinstance(stage_metrics, dict) and any(key.startswith('threshold_') for key in stage_metrics.keys()):
                            # Multiple thresholds case
                            for threshold_key, metrics in stage_metrics.items():
                                if threshold_key.startswith('threshold_'):
                                    threshold_value = threshold_key.replace('threshold_', '')
                                    row_data = {
                                        'stage': stage,
                                        'model_type': get_model_type_name(stage, args),
                                        'training_dataset': training_dataset,
                                        'evaluation_dataset': dataset_name,
                                        'threshold': threshold_value,
                                        'accuracy': metrics.get('accuracy', 0.0),
                                        'loss': metrics.get('loss', 0.0),
                                        'specificity': metrics.get('specificity', 0.0),
                                        'sensitivity': metrics.get('sensitivity', 0.0),
                                        'f1': metrics.get('f1', 0.0),
                                        'precision': metrics.get('precision', 0.0),
                                        'recall': metrics.get('recall', 0.0),
                                        'rocauc': metrics.get('rocauc', 0.0)
                                    }
                                    
                                    # Get size_mb and num_params from stage_metrics (added by evaluate_datasets_generic)
                                    row_data['size_mb'] = stage_metrics.get('size_mb', 0.0)
                                    row_data['num_params'] = stage_metrics.get('num_params', 0)
                                    
                                    # Fallback: get from model_sizes if not in metrics
                                    if row_data['size_mb'] == 0.0 and stage in performance.dict['model_sizes']:
                                        size_info = performance.dict['model_sizes'][stage]
                                        row_data['size_mb'] = size_info['size_mb']
                                        row_data['num_params'] = size_info['num_params']
                                    
                                    cross_results_data.append(row_data)
                        else:
                            # Single threshold case (backward compatible)
                            metrics = stage_metrics
                            row_data = {
                                'stage': stage,
                                'model_type': get_model_type_name(stage, args),
                                'training_dataset': training_dataset,
                                'evaluation_dataset': dataset_name,
                                'threshold': str(args.threshold[0]) if isinstance(args.threshold, list) else str(args.threshold),
                                'accuracy': metrics.get('accuracy', 0.0),
                                'loss': metrics.get('loss', 0.0),
                                'specificity': metrics.get('specificity', 0.0),
                                'sensitivity': metrics.get('sensitivity', 0.0),
                                'f1': metrics.get('f1', 0.0),
                                'precision': metrics.get('precision', 0.0),
                                'recall': metrics.get('recall', 0.0),
                                'rocauc': metrics.get('rocauc', 0.0)
                            }
                            
                            # Get size_mb and num_params from metrics
                            row_data['size_mb'] = metrics.get('size_mb', 0.0)
                            row_data['num_params'] = metrics.get('num_params', 0)
                            
                            # Fallback: get from model_sizes if not in metrics
                            if row_data['size_mb'] == 0.0 and stage in performance.dict['model_sizes']:
                                size_info = performance.dict['model_sizes'][stage]
                                row_data['size_mb'] = size_info['size_mb']
                                row_data['num_params'] = size_info['num_params']
                            
                            cross_results_data.append(row_data)
        
        if cross_results_data:
            cross_df = pd.DataFrame(cross_results_data)
            cross_csv_path = os.path.join(results_dir, 'cross_dataset_results.csv')
            cross_df.to_csv(cross_csv_path, index=False)
            print(f"Cross-dataset results exported to CSV: {cross_csv_path}")
            print(f"Exported {len(cross_results_data)} cross-dataset evaluation results")
        else:
            print("No cross-dataset results to export")
    
    # CSV output for individual dataset results
    individual_csv_path = export_individual_dataset_results_to_csv(performance, args, results_dir)
    
    return csv_path, cross_csv_path, individual_csv_path


def export_individual_dataset_results_to_csv(performance, args, results_dir):
    """Export individual dataset results to CSV file"""
    import pandas as pd
    
    if 'individual_dataset_results' not in performance.dict or not performance.dict['individual_dataset_results']:
        print("No individual dataset results to export")
        return None
    
    individual_results_data = []
    stages_order = ['teacher', 'original', 'student_kd', 'pruned', 'finetuned', 'quantized', 'pruned_quantized']
    
    for dataset_name, dataset_results in performance.dict['individual_dataset_results'].items():
        for stage in stages_order:
            if stage in dataset_results:
                stage_metrics = dataset_results[stage]
                
                # Check if stage_metrics contains threshold results (nested structure)
                if isinstance(stage_metrics, dict) and any(key.startswith('threshold_') for key in stage_metrics.keys()):
                    # Multiple thresholds case
                    for threshold_key, metrics in stage_metrics.items():
                        if threshold_key.startswith('threshold_'):
                            threshold_value = threshold_key.replace('threshold_', '')
                            row_data = {
                                'stage': stage,
                                'model_type': get_model_type_name(stage, args),
                                'dataset': dataset_name,
                                'threshold': threshold_value,
                                'accuracy': metrics.get('accuracy', 0.0),
                                'loss': metrics.get('loss', 0.0),
                                'specificity': metrics.get('specificity', 0.0),
                                'sensitivity': metrics.get('sensitivity', 0.0),
                                'f1': metrics.get('f1', 0.0),
                                'precision': metrics.get('precision', 0.0),
                                'recall': metrics.get('recall', 0.0),
                                'rocauc': metrics.get('rocauc', 0.0)
                            }
                            
                            # Get size_mb and num_params from stage_metrics
                            row_data['size_mb'] = stage_metrics.get('size_mb', 0.0)
                            row_data['num_params'] = stage_metrics.get('num_params', 0)
                            
                            # Fallback: get from model_sizes if not in metrics
                            if row_data['size_mb'] == 0.0 and stage in performance.dict['model_sizes']:
                                size_info = performance.dict['model_sizes'][stage]
                                row_data['size_mb'] = size_info['size_mb']
                                row_data['num_params'] = size_info['num_params']
                            
                            individual_results_data.append(row_data)
                else:
                    # Single threshold case (backward compatible)
                    metrics = stage_metrics
                    row_data = {
                        'stage': stage,
                        'model_type': get_model_type_name(stage, args),
                        'dataset': dataset_name,
                        'threshold': str(args.threshold[0]) if isinstance(args.threshold, list) else str(args.threshold),
                        'accuracy': metrics.get('accuracy', 0.0),
                        'loss': metrics.get('loss', 0.0),
                        'specificity': metrics.get('specificity', 0.0),
                        'sensitivity': metrics.get('sensitivity', 0.0),
                        'f1': metrics.get('f1', 0.0),
                        'precision': metrics.get('precision', 0.0),
                        'recall': metrics.get('recall', 0.0),
                        'rocauc': metrics.get('rocauc', 0.0)
                    }
                    
                    # Get size_mb and num_params from metrics
                    row_data['size_mb'] = metrics.get('size_mb', 0.0)
                    row_data['num_params'] = metrics.get('num_params', 0)
                    
                    # Fallback: get from model_sizes if not in metrics
                    if row_data['size_mb'] == 0.0 and stage in performance.dict['model_sizes']:
                        size_info = performance.dict['model_sizes'][stage]
                        row_data['size_mb'] = size_info['size_mb']
                        row_data['num_params'] = size_info['num_params']
                    
                    individual_results_data.append(row_data)
    
    if individual_results_data:
        df = pd.DataFrame(individual_results_data)
        csv_path = os.path.join(results_dir, 'individual_dataset_results.csv')
        df.to_csv(csv_path, index=False)
        print(f"Individual dataset results exported to CSV: {csv_path}")
        print(f"Exported {len(individual_results_data)} individual dataset evaluation results")
        return csv_path
    
    return None

def get_model_type_name(stage, args):
    """Get model type name from stage name"""
    if stage == 'teacher':
        return args.teacher_model if hasattr(args, 'teacher_model') else 'teacher'
    elif stage == 'original':
        return args.model
    elif stage == 'student_kd':
        return args.student_model if hasattr(args, 'student_model') else args.model
    elif stage in ['pruned', 'finetuned']:
        return f"{args.model}_pruned"
    elif stage in ['quantized', 'pruned_quantized']:
        base_name = args.model
        if 'pruned' in stage:
            base_name += "_pruned"
        return f"{base_name}_quantized"
    else:
        return args.model


def get_model_size(model, model_name="model"):
    """Calculate model size (kB) and number of parameters"""
    # Save to temporary file and measure size
    with tempfile.NamedTemporaryFile(delete=True) as tmp_file:
        torch.save(model.state_dict(), tmp_file.name)
        size_mb = os.path.getsize(tmp_file.name) / (1024)
    
    # Calculate number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    
    return size_mb, num_params


class IndividualDataset(torch.utils.data.Dataset):
    """Dataset class for individual datasets"""
    def __init__(self, dataset_data):
        self.data = dataset_data['data']
        self.targets = dataset_data['targets']
        self.buzztypes = dataset_data['buzztypes']
        self.wavs = dataset_data['wavs']
        self.segments = dataset_data['segments']
        self.locations = dataset_data['locations']
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return (self.data[idx], self.targets[idx], self.buzztypes[idx], 
                self.wavs[idx], self.segments[idx], self.locations[idx])


def split_test_loader_by_dataset(test_loader, dataset_names):
    """Split unified test loader by shortened dataset names"""
    shortened_names = [shorten_dataset_name(name) for name in dataset_names]
    individual_datasets = {name: {'data': [], 'targets': [], 'buzztypes': [], 'wavs': [], 'segments': [], 'locations': []} 
                          for name in shortened_names}
    
    # Get data from test_loader and split
    for batch_data, batch_targets, batch_buzztypes, batch_wavs, batch_segments, batch_locations in test_loader:
        for i in range(len(batch_data)):
            location = batch_locations[i]
            # Extract shortened dataset name from location
            for dataset_name in shortened_names:
                if location.startswith(f'{dataset_name}_') or location == dataset_name:
                    individual_datasets[dataset_name]['data'].append(batch_data[i])
                    individual_datasets[dataset_name]['targets'].append(batch_targets[i])
                    individual_datasets[dataset_name]['buzztypes'].append(batch_buzztypes[i])
                    individual_datasets[dataset_name]['wavs'].append(batch_wavs[i])
                    individual_datasets[dataset_name]['segments'].append(batch_segments[i])
                    individual_datasets[dataset_name]['locations'].append(batch_locations[i])
                    break
    
    # Create DataLoaders
    individual_loaders = {}
    for dataset_name, dataset_data in individual_datasets.items():
        if len(dataset_data['data']) > 0:
            individual_dataset = IndividualDataset(dataset_data)
            individual_loaders[dataset_name] = torch.utils.data.DataLoader(
                individual_dataset, batch_size=128, shuffle=False, drop_last=False)
    
    return individual_loaders


def evaluate_datasets_generic(model, test_loaders, device, evaluate_func, performance, stage_name, 
                             evaluation_type='cross', use_cpu=False, **kwargs):
    """
    Unified generic evaluation function
    
    Args:
        model: Model to evaluate
        test_loaders: Dictionary of DataLoaders with dataset names as keys
        device: Computing device
        evaluate_func: Evaluation function (evaluate_deep_learning_model or evaluate_ml_model)
        performance: Performance recording object
        stage_name: Evaluation stage name
        evaluation_type: 'cross' or 'individual'
        use_cpu: CPU usage flag
        **kwargs: Additional arguments to pass to evaluation function
    """
    if not test_loaders:
        return
    
    # Determine result storage location based on evaluation type
    if evaluation_type == 'cross':
        result_key = 'cross_dataset_results'
        print_header = f'=== Cross-dataset evaluation for {stage_name} ==='
    elif evaluation_type == 'individual':
        result_key = 'individual_dataset_results'
        print_header = f'=== Individual dataset evaluation for {stage_name} ==='
    else:
        raise ValueError(f"Invalid evaluation_type: {evaluation_type}. Must be 'cross' or 'individual'")
    
    print(print_header)
    
    # Evaluate on each dataset
    for dataset_name, test_loader in test_loaders.items():
        print(f'Evaluating on {dataset_name}:')
        metrics = {}
        evaluate_func(model, test_loader, device, use_cpu=use_cpu, result_storage=metrics, **kwargs)
        if isinstance(model, torch.nn.Module):
            quantized_size_mb, quantized_params = get_model_size(model, "quantized_model")
        else:
            quantized_size_mb, quantized_params = 0.0, 0
        metrics['size_mb'] = quantized_size_mb
        metrics['num_params'] = quantized_params
        
        if result_key not in performance.dict:
            performance.dict[result_key] = {}
        if dataset_name not in performance.dict[result_key]:
            performance.dict[result_key][dataset_name] = {}
        performance.dict[result_key][dataset_name][stage_name] = metrics
        
        # print(f'\t{dataset_name} accuracy ({stage_name}): {metrics["accuracy"]:.2f}%')


def evaluate_all_datasets(model, individual_loaders, cross_loaders, device, evaluate_func, 
                         performance, stage_name, use_cpu=False, **kwargs):
    """
    Unified function to evaluate individual and cross-datasets in batch
    
    Args:
        model: Model to evaluate
        individual_loaders: Dictionary of DataLoaders for individual datasets
        cross_loaders: Dictionary of DataLoaders for cross-datasets
        device: Computing device
        evaluate_func: Evaluation function (evaluate_deep_learning_model or evaluate_ml_model)
        performance: Performance recording object
        stage_name: Evaluation stage name
        use_cpu: CPU usage flag
        **kwargs: Additional arguments to pass to evaluation function
    """
    # Individual dataset evaluation
    if individual_loaders:
        evaluate_datasets_generic(model, individual_loaders, device, evaluate_func, 
                                performance, stage_name, 'individual', use_cpu, **kwargs)
    
    # Cross-dataset evaluation
    if cross_loaders:
        evaluate_datasets_generic(model, cross_loaders, device, evaluate_func, 
                                performance, stage_name, 'cross', use_cpu, **kwargs)


# Functions for backward compatibility (deprecated)
def evaluate_cross_datasets_generic(model, cross_test_loaders, device, evaluate_func, performance, stage_name, use_cpu=False, **kwargs):
    """Deprecated: Please use evaluate_datasets_generic"""
    print("Warning: evaluate_cross_datasets_generic is deprecated. Use evaluate_datasets_generic with evaluation_type='cross'")
    return evaluate_datasets_generic(model, cross_test_loaders, device, evaluate_func, performance, stage_name, 'cross', use_cpu, **kwargs)


def evaluate_individual_datasets_generic(model, individual_test_loaders, device, evaluate_func, performance, stage_name, use_cpu=False, **kwargs):
    """Deprecated: Please use evaluate_datasets_generic"""
    print("Warning: evaluate_individual_datasets_generic is deprecated. Use evaluate_datasets_generic with evaluation_type='individual'")
    return evaluate_datasets_generic(model, individual_test_loaders, device, evaluate_func, performance, stage_name, 'individual', use_cpu, **kwargs)
