import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import sklearn
from sklearn import mixture
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from mpl_toolkits.axes_grid1 import ImageGrid
import numpy as np
import time
import sys
import random
import argparse

def setup_environment():
    """Environment and parameter configuration"""
    EOL = os.path.join('/home/yagiryo/jsi/Acoustic-Monitoring-of-Solitary-Bee-Activity-at-Nesting-Boxes-Paper')  # Change accordingly
    sys.path.append(EOL)

    import gnezdilnice_train
    import gnezdilnice_plotters
    import gnezdilnice_dataloader
    import gnezdilnice_models
    import gnezdilnice_utils

    # Define paths
    GNEZDILNICE = os.path.join(EOL)
    DATA = gnezdilnice_utils.check_folder(os.path.join(GNEZDILNICE, 'journal'))
    RESULTS = gnezdilnice_utils.check_folder(os.path.join(GNEZDILNICE, 'results', 'final', 'revision'))
    OUTPUTS = gnezdilnice_utils.check_folder(os.path.join(GNEZDILNICE, 'outputs'))


    # Setup parameters
    parser = argparse.ArgumentParser(description='PyTorch Training')
    parser.add_argument('--dataset', default='gnezdilnice_spectrograms_50-1450_128', nargs='*')
    parser.add_argument('--model', default='resnet9', type=str)
    parser.add_argument('--method', default='base', type=str)
    parser.add_argument('--split', default='cv', type=str, help='type of experiment (cross-validation, loso)')
    parser.add_argument('--faint', default=False, type=str, help='are faint buzzes included')
    parser.add_argument('--high', default=False, type=str, help='are high buzzes included')
    parser.add_argument('--seed_data', default=3, type=int, help='dataset seed when selecting folds')
    parser.add_argument('--num_epochs', default=100, type=int)
    parser.add_argument('--num_steps', default=100, type=int)
    parser.add_argument('--batch_size', default=128, type=int, help='train batchsize')
    parser.add_argument('--lr_max', default=0.01, type=float, help='maximum allowed learning rate')
    parser.add_argument('--use_sched', default=True, type=bool, help='whether to use learning rate scheduler')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='weight decay (L2 penalty)')
    parser.add_argument('--grad_clip', default=0.1, type=float, help='gradient clipping to prevent exploding gradients')
    parser.add_argument('--depth', default=0, type=int)
    parser.add_argument('--quantize', default="False", type=str, help='enable model quantization')
    parser.add_argument('--quantize_backend', default='fbgemm', type=str, help='quantization backend')
    parser.add_argument('--calibration_batches', default=300, type=int, help='number of batches for calibration')
    parser.add_argument('--pruning', default=False, type=bool, help='enable model pruning')
    parser.add_argument('--pruning_ratio', default=0.5, type=float, help='pruning ratio (0.0-1.0)')
    parser.add_argument('--pruning_importance', default='L1', type=str, help='importance metric (L1, L2, Random)')
    parser.add_argument('--finetune_epochs', default=5, type=int, help='epochs for fine-tuning after pruning')
    parser.add_argument('--finetune_lr', default=1e-4, type=float, help='learning rate for fine-tuning')
    parser.add_argument('--kd', default=False, type=bool, help='enable knowledge distillation')
    parser.add_argument('--kd_alpha', default=0.7, type=float, help='weight for distillation loss (0.0-1.0)')
    parser.add_argument('--kd_temperature', default=4.0, type=float, help='temperature for knowledge distillation')
    parser.add_argument('--teacher_model', default='resnet9', type=str, help='teacher model name')
    parser.add_argument('--student_model', default='beenettiny', type=str, help='student model name')
    parser.add_argument('--DATA', default=DATA, type=str, help='path to data')
    parser.add_argument('--RESULTS', default=RESULTS, type=str, help='path to results')
    parser.add_argument('--seed_fix', default=4, type=int, help='seed to fix the numpy, random, torch, and os random seeds')
    parser.add_argument('--cross_dataset', default=None,  nargs='*', help='cross-dataset evaluation dataset name')
    parser.add_argument('--threshold', default=[0.5], nargs='*', type=float,
                    help='classification threshold(s) for predictions (0.0-1.0), can specify multiple values')
    parser.add_argument('--class_weights', default=[1.0, 1.0], nargs=2, type=float,
                    help='class weights [weight_class0, weight_class1]')
    parser.add_argument('--dataset_lodo', default=False, type=bool, help='use leave-one-dataset-out approach')
    parser.add_argument('--width_mult', default=1.0, type=float,
                    help='width multiplier for MobileNetV2 (default: 1.0)')
    parser.add_argument('--target_domain_dataset', default=None, type=str,
                    help='target-domain dataset name for the domain-shift data-efficiency experiment (e.g. patagonian_spectrograms_50-1450_128)')
    parser.add_argument('--target_domain_fractions', default=[0.0, 0.01, 0.05, 0.10, 0.25, 1.0], nargs='*', type=float,
                    help='fractions of the (post faint/high-filter) target dataset total size to inject into training; '
                         '0.0 = source-only baseline, 1.0 = all training-eligible target-domain data')
    parser.add_argument('--target_domain_heldout_fold', default=1, type=int,
                    help='which cv fold (1-5, location x label stratified) of the target dataset is reserved as the fixed held-out test set')
    parser.add_argument('-f')  # dummy argument to prevent an error
    args = parser.parse_args()
    # args.dataset = ['dahlbomii_spectrograms_50-1450_128_4sec', 'cmrlji_spectrograms_150-1450_128']  # Example of multiple datasets
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('Device set to: cuda')
    else:
        device = torch.device('cpu')
        print('Device set to: cpu')

    return args, device, DATA, RESULTS, OUTPUTS

def load_dataset(args, DATA):
    """Load dataset (supports single and multiple datasets)"""
    import gnezdilnice_utils
    
    def load_single_dataset(dataset_name):
        """Load single dataset"""
        DATASET_PATH = os.path.join(DATA, f'{dataset_name}.dat')
        dataset = gnezdilnice_utils.file2dict(DATASET_PATH)
        print(f'Dataset {DATASET_PATH} loaded - {len(dataset["data"])} samples')
        return dataset
    
    if isinstance(args.dataset, list):
        # Multiple datasets case
        datasets = []
        print(f'Loading {len(args.dataset)} datasets:')
        for i, dataset_name in enumerate(args.dataset):
            dataset = load_single_dataset(dataset_name)
            datasets.append(dataset)
            print(f'Dataset keys: {dataset.keys()}')
        print(f'Total datasets loaded: {len(datasets)}')
        return datasets
    else:
        # Single dataset case (as before)
        dataset = load_single_dataset(args.dataset)
        print('Dataset keys:', dataset.keys())
        return dataset

def load_model(args, device):
    """Helper function for loading model"""
    import gnezdilnice_utils
    import gnezdilnice_models
    
    RESULTS_ARGS = gnezdilnice_utils.results_dir(args)
    MODEL = os.path.join(RESULTS_ARGS, 'model.pth')
    
    # Initialize appropriate model based on model type
    if args.model == 'resnet9':
        model = gnezdilnice_models.ResNet9(num_classes=2, quantize=args.quantize)
    elif args.model == 'beenettiny':
        model = gnezdilnice_models.BeeNetTinyModel(num_classes=2, quantize=args.quantize)
    elif args.model == 'beenet':
        model = gnezdilnice_models.BeeNetModel(num_classes=2, quantize=args.quantize)
    elif args.model == 'beenetnormal':
        model = gnezdilnice_models.BeeNetNormalModel(num_classes=2, quantize=args.quantize)
    elif args.model == 'mobilenetv2':
        model = gnezdilnice_models.MobileNetV2Model(num_classes=2, quantize=args.quantize)
    else:
        # Default is ResNet9 (for backward compatibility)
        model = gnezdilnice_models.ResNet9(num_classes=2, quantize=args.quantize)
    
    model = nn.DataParallel(model)  # sets to all available cuda devices
    model.to(device)
    model.load_state_dict(torch.load(MODEL))
    model.eval()
    return model

def predict_buzz_probabilities_rec(data, seed_datas, device, args):
    """Predict buzz probability from recording data"""
    # find minimum of whole dataset
    data_min = -1.891314
    data_rec = torch.tensor(data)
    # initialize empty data_rec
    data_rec_halves = torch.ones((data_rec.shape[0]+1, data_rec.shape[1], data_rec.shape[2]))*data_min

    for drh, d in zip(data_rec_halves, data_rec):
        drh[:, :64] = d[:, :64]
    data_rec_halves[-1][:, 64:] = data_rec[-1][:, 64:]
    data_rec_halves = data_rec_halves[:, None, :, :]

    # Check models trained on the whole data (different data shuffle)
    pred_proba_persec_allseeds = []
    for seed_data in seed_datas:
        args.seed_data = seed_data
        # load the model
        model = load_model(args, device)
        # iterate over data in smaller chunkes not to overflow the memory
        batch = 64
        start_index = 0
        end_index = batch
        pred_proba_seed = []
        with torch.no_grad():
            for i in range(int(np.ceil(data_rec_halves.shape[0]/batch))):
                data_rec_batch = data_rec_halves[start_index:end_index].to(device)
                output = model(data_rec_batch)
                pred_proba = F.softmax(output, dim=1).cpu().detach().numpy()[:, 1]  # buzz prediction probability
                pred_proba_seed = pred_proba_seed + list(pred_proba)
                start_index = start_index + batch
                end_index = end_index + batch
                if end_index > data_rec.shape[0]:
                    end_index = data_rec.shape[0]
        pred_proba_persec_seed = [x for x in pred_proba_seed for _ in (0, 1)]
        pred_proba_persec_allseeds.append(pred_proba_persec_seed)
    mean_array = np.mean(pred_proba_persec_allseeds, axis=0)
    std_array = np.std(pred_proba_persec_allseeds, axis=0)
    return mean_array, std_array, pred_proba_persec_allseeds

def plot_buzz_probablity(pp_mean, pp_std, RECORDING, args, OUTPUTS, save=True):
    """Plot buzz probability"""
    color = 'orange'
    plt.figure(figsize=(25, 2))
    upper = [min(1, x+sd) for x, sd in zip(pp_mean, pp_std)]
    lower = [max(0, x-sd) for x, sd in zip(pp_mean, pp_std)]
    times = np.arange(0.5, len(pp_mean)+0.5, 1)
    plt.plot(pp_mean, color=color)
    plt.fill_between(times, lower, upper, alpha=0.25, color=color)
    plt.xlim(left=0, right=len(pp_mean)+1)
    plt.title(RECORDING)
    plt.ylabel('Buzz probability')
    plt.xlabel('Time [s]')
    plt.xticks(np.arange(0, len(pp_mean), 60*5))
    FN = os.path.join(OUTPUTS, f'buzzproba_{args.dataset}_{args.method}_fnt={args.faint}_high={args.high}_epochs={args.num_epochs}_bs={args.batch_size}_lrmax={args.lr_max}_{RECORDING}.pdf')
    plt.grid()
    plt.tight_layout()
    if save:
        plt.savefig(FN, dpi=600)
    plt.show()
    plt.close()
    return

def predict_labels(data, seed_datas, device, args):
    """Predict labels"""
    # find minimum of whole dataset
    data_min = -1.891314
    data_rec = torch.tensor(data)
    data_rec = data_rec[:, None, :, :]
    pred_proba_persec_allseeds = []
    for seed_data in seed_datas:
        args.seed_data = seed_data
        # load the model
        model = load_model(args, device)
        # iterate over data in smaller chunkes not to overflow the memory
        batch = 64
        start_index = 0
        end_index = batch
        pred_proba_seed = []
        with torch.no_grad():
            for i in range(int(np.ceil(data_rec.shape[0]/batch))):
                data_rec_batch = data_rec[start_index:end_index].to(device)
                output = model(data_rec_batch)
                pred_proba = F.softmax(output, dim=1).cpu().detach().numpy()[:, 1]  # buzz prediction probability
                pred_proba_seed = pred_proba_seed + list(pred_proba)
                start_index = start_index + batch
                end_index = end_index + batch
                if end_index > data_rec.shape[0]:
                    end_index = data_rec.shape[0]
        pred_proba_persec_allseeds.append(pred_proba_seed)
    mean_array = np.mean(pred_proba_persec_allseeds, axis=0)
    std_array = np.std(pred_proba_persec_allseeds, axis=0)
    pred_array = [0 if value < 0.5 else 1 for value in mean_array]
    return mean_array, std_array, pred_array

def run_cross_validation(args, dataset, device):
    """Cross validation approach"""
    import gnezdilnice_train
    import gnezdilnice_utils
    import gnezdilnice_ml_models
    
    print("=== Cross validation approach ===")
    # args.model = 'resnet9'  # use xgboost for CV
    # args.dataset = 'cmrlji_spectrograms_150-1450_128'  # cross-dataset evaluation dataset name
    # args.cross_dataset = 'gnezdilnice_spectrograms_50-1450_128'
    args.split = 'cv'
    args.batch_size = 64
    args.num_epochs = 20
    args.lr_max = 0.001
    args.faint = False
    args.high = False
    args.method = 'base'
    # args.quantize = "int8"  # use int8 quantization for CV
    # args.quantize_backend = 'qnnpack'
    # args.calibration_batches = 300
    # args.pruning = True  # pruning is not used in the CV experiments
    # args.pruning_ratio = 0.5
    # args.pruning_importance = 'L1'
    # args.finetune_epochs = 5
    # args.finetune_lr = 1e-4
    # args.kd = True  # knowledge distillation is not used in the CV experiments
    # args.kd_alpha = 0.2
    # args.kd_temperature = 2.0
    # args.teacher_model = 'resnet9'
    # args.student_model = 'beenettiny'
    
    # For debugging: Display arguments
    print("=== Command line arguments ===")
    print(f"Model: {args.model}")
    print(f"Quantize: {args.quantize}")
    print(f"Quantize backend: {args.quantize_backend}")
    print(f"Pruning: {args.pruning}")
    print(f"Pruning ratio: {args.pruning_ratio}")
    print(f"Pruning importance: {args.pruning_importance}")
    print("==============================")
    
    for seed in [1, 2, 3, 4, 5]:
        args.seed_data = seed
        if gnezdilnice_utils.experiment_already_done(args):
            print('Already done:', gnezdilnice_utils.results_dir(args))
            continue
        
        # Call appropriate training function based on model type
        if gnezdilnice_ml_models.is_ml_model(args.model):
            import gnezdilnice_ml_train
            gnezdilnice_ml_train.train_ml_model(args, dataset, device)
        else:
            gnezdilnice_train.train_model(args, dataset, device)

def run_leave_one_location_out(args, dataset, device):
    """Leave-One-Location-Out Approach"""
    import gnezdilnice_train
    import gnezdilnice_utils
    import gnezdilnice_ml_models
    
    print("=== Leave-One-Location-Out Approach ===")
    args.dataset = 'cmrlji_spectrograms_150-1450_128'  # use dahlbomii dataset for this approach
    args.split = 'loc'
    args.batch_size = 64
    args.num_epochs = 20
    args.lr_max = 0.001
    args.faint = False
    args.high = False
    
    # Seed configuration per dataset
    if 'gnezdilnice_spectrograms' in args.dataset:
        seeds = [1, 2, 3]  # Original gnezdilnice
    elif 'dahlbomii_spectrograms' in args.dataset:
        seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9]  # All locations in dahlbomii
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    
    for seed in seeds:
        args.seed_data = seed
        if gnezdilnice_utils.experiment_already_done(args):
            print('Already done:', gnezdilnice_utils.results_dir(args))
            continue
        
        # Call appropriate training function based on model type
        if gnezdilnice_ml_models.is_ml_model(args.model):
            import gnezdilnice_ml_train
            gnezdilnice_ml_train.train_ml_model(args, dataset, device)
        else:
            gnezdilnice_train.train_model(args, dataset, device)

def run_train_all_data(args, dataset, device):
    """Train on all data"""
    import gnezdilnice_train
    import gnezdilnice_ml_models
    import gnezdilnice_utils
    
    print("=== Train on all data ===")
    # select hyperparameters based on the CV experiments
    # args.model = 'resnet9'
    # args.dataset = 'cmrlji_spectrograms_150-1450_128'
    # args.cross_dataset = ['gnezdilnice_spectrograms_50-1450_128', 'bande_spectrograms_150-1450_128_corrected-labels_selection']
    args.split = 'alltrain'
    args.batch_size = 64
    args.num_epochs = 20
    args.lr_max = 0.001
    args.faint = False
    args.high = False
    args.method = 'base'
    # args.quantize = True
    # args.quantize_backend = 'qnnpack'
    # args.calibration_batches = 50
    
    for seed_data in [1, 2, 3, 4, 5]:
        args.seed_data = seed_data
        if gnezdilnice_utils.experiment_already_done(args):
            print('Already done:', gnezdilnice_utils.results_dir(args))
            continue
        # Call appropriate training function based on model type
        if gnezdilnice_ml_models.is_ml_model(args.model):
            import gnezdilnice_ml_train
            gnezdilnice_ml_train.train_ml_model(args, dataset, device)
        else:
            gnezdilnice_train.train_model(args, dataset, device)

def run_target_domain_experiment(args, other_datasets, device):
    import gnezdilnice_train
    import gnezdilnice_utils
    import gnezdilnice_dataloader
    import gnezdilnice_ml_models
    import random
    import copy

    print("=== Target-domain data-efficiency experiment ===")
    if not args.target_domain_dataset:
        raise ValueError('--target_domain_dataset must be set for this experiment')

    other_names = list(args.dataset) if isinstance(args.dataset, list) else [args.dataset]
    if not isinstance(other_datasets, list):
        other_datasets = [other_datasets]

    args.split = 'alltrain'
    args.batch_size = 64
    args.num_epochs = 20
    args.lr_max = 0.001
    args.faint = False
    args.high = False
    args.dataset_lodo = False  # balancing of the 3 source datasets is done manually below

    # --- Carve out a FIXED held-out test set from the target-domain dataset ---
    TARGET_PATH = os.path.join(args.DATA, f'{args.target_domain_dataset}.dat')
    target_raw = gnezdilnice_utils.file2dict(TARGET_PATH)

    target_split = gnezdilnice_dataloader.dataset_gnezdilnice(
        dataset=target_raw, split='cv', method='base',
        faint_bool=args.faint, high_bool=args.high, mode='test',
        seed_data=args.target_domain_heldout_fold, transform=None,
    )
    heldout_dict = {
        'data': target_split.data_test, 'label': target_split.label_test,
        'wav': target_split.wav_test, 'segment': target_split.segment_test,
        'buzz_type': target_split.buzztype_test, 'location': target_split.location_test,
    }
    pool_dict = {
        'data': target_split.data_train, 'label': target_split.label_train,
        'wav': target_split.wav_train, 'segment': target_split.segment_train,
        'buzz_type': target_split.buzztype_train, 'location': target_split.location_train,
    }
    total_target_size = len(heldout_dict['label']) + len(pool_dict['label'])
    print(f'\tTarget dataset ({args.target_domain_dataset}) total (post faint/high filter): {total_target_size}')
    print(f'\tFixed held-out test set (cv fold {args.target_domain_heldout_fold}): {len(heldout_dict["label"])} segments')
    print(f'\tTraining-eligible pool: {len(pool_dict["label"])} segments')

    target_short = gnezdilnice_utils.shorten_dataset_name(args.target_domain_dataset)
    cross_name = f'{target_short}_heldout_fold{args.target_domain_heldout_fold}'

    # Build the fixed held-out test loader ONCE; reused unmodified for every condition below
    test_args = copy.deepcopy(args)
    test_args.split = 'alltest'
    heldout_loader = gnezdilnice_dataloader.dataloader_gnezdilnice(test_args, heldout_dict).run(mode='test')

    rng = random.Random(args.seed_fix)
    min_total = min(len(ds['label']) for ds in other_datasets)
    balanced_sources = []
    for ds in other_datasets:
        chosen = gnezdilnice_train.stratified_sample_to_total(ds['label'], min_total, rng)
        balanced_sources.append(gnezdilnice_train.subset_dataset_dict(ds, chosen))

    target_subsets = {}  # fraction -> dataset dict, for fraction > 0
    for fraction in args.target_domain_fractions:
        if fraction <= 0.0:
            continue
        if fraction >= 1.0:
            target_subsets[fraction] = pool_dict
            continue
        target_total = min(len(pool_dict['label']), max(1, round(fraction * total_target_size)))
        chosen = gnezdilnice_train.stratified_sample_to_total(pool_dict['label'], target_total, random.Random(args.seed_fix))
        target_subsets[fraction] = gnezdilnice_train.subset_dataset_dict(pool_dict, chosen)
        print(f'\tfraction={fraction}: target_total={target_total}, n_chosen={len(chosen)}')

    for seed_data in [1, 2, 3, 4, 5]:
        args.seed_data = seed_data

        for fraction in args.target_domain_fractions:
            args.method = f'targetdomain_frac{fraction:.3f}_fold{args.target_domain_heldout_fold}'
            args.cross_dataset = [cross_name]
            args.cross_test_loaders_override = {cross_name: heldout_loader}

            if fraction <= 0.0:
                n_target = 0
                train_data = balanced_sources
                dataset_names_this_run = other_names
            else:
                target_subset = target_subsets[fraction]
                n_target = len(target_subset['label'])
                train_data = balanced_sources + [target_subset]
                dataset_names_this_run = other_names + [f'{args.target_domain_dataset}_subset_f{fraction:.3f}']

            args.dataset = dataset_names_this_run

            if gnezdilnice_utils.experiment_already_done(args):
                print('Already done:', gnezdilnice_utils.results_dir(args))
                continue

            print(f'\n--- seed_data={seed_data}, target fraction={fraction} (n_target={n_target}) ---')
            if gnezdilnice_ml_models.is_ml_model(args.model):
                import gnezdilnice_ml_train
                gnezdilnice_ml_train.train_ml_model(args, train_data, device)
            else:
                gnezdilnice_train.train_model(args, train_data, device)

    args.dataset = other_names


def run_validation(args, device, DATA, OUTPUTS):
    """Validation: make predictions on the validation data using a model trained on all data"""
    import gnezdilnice_utils
    
    print("=== Validation ===")
    # trained models args
    # args.model = 'resnet9'
    args.split = 'alltrain'
    args.batch_size = 64
    args.num_epochs = 3
    args.lr_max = 0.001
    args.faint = False
    args.high = False
    args.method = 'base'
    seed_datas = [1,2,3,4,5]  # seeds for the models trained on all data

    VALID_DATAS = [
        'gnezdilnice_validation-20240314140023-001_crop_spectrograms_50-1450_128.dat',
        'gnezdilnice_validation-20240314145532-002_crop_spectrograms_50-1450_128.dat',
    ]

    for VALID_DATA in VALID_DATAS:
        DICT = os.path.join(OUTPUTS, f'output_{VALID_DATA.split(".dat")[0]}.pkl')
        print(f'Getting output for: {VALID_DATA.split(".dat")[0]}')
        DATASET = os.path.join(DATA, VALID_DATA)
        outputs = {}
        print(f'\t{DATASET}')
        dataset = gnezdilnice_utils.file2dict(DATASET)
        data = np.array(dataset['data'])
        location_rec = np.array(dataset['location'], dtype='str')[0]
        date_rec = np.array(dataset['datetime'], dtype='str')[0].split(' ')[0]
        time_rec = np.array(dataset['datetime'], dtype='str')[0].split(' ')[1]
        # get output
        pp_mean, pp_std, _ = predict_labels(data, seed_datas, device, args)
        # plot
        plot_buzz_probablity(pp_mean, pp_std, VALID_DATA.split(".dat")[0], args, OUTPUTS, save=False)
        # write to dictionary
        outputs_date = {
            'location': location_rec,
            'time': time_rec,
            'buzz_mean': pp_mean,
            'buzz_std': pp_std,
        }
        outputs[date_rec] = outputs_date
        gnezdilnice_utils.save_dict(outputs, DICT)
        print(f'Saved outputs to: {DICT}')

def main():
    """Main execution function"""
    # Environment setup
    args, device, DATA, RESULTS, OUTPUTS = setup_environment()
    
    # Load dataset
    dataset = load_dataset(args, DATA)
    
    # Uncomment the section you want to execute
    
    # Step 1: Cross validation (5-fold CV: train on 4/5, evaluate on 1/5, repeat 5 times)
    # run_cross_validation(args, dataset, device)
    
    # Step 2: Leave-One-Location-Out (evaluate by excluding each location one at a time)
    # run_leave_one_location_out(args, dataset, device)
    
    # Step 3: Train on all data (train model on all data, no evaluation)
    # run_train_all_data(args, dataset, device)

    # # Step 4: Validation
    # run_validation(args, device, DATA, OUTPUTS)

    # # Step 5: Target-domain data-efficiency experiment (Patagonia domain-shift mitigation)
    # # --dataset should be the 3 'other' source datasets, --target_domain_dataset the difficult target
    run_target_domain_experiment(args, dataset, device)

if __name__ == "__main__":
    main()
