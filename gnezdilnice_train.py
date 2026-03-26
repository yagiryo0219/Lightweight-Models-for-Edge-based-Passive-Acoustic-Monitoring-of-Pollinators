import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import time
import random
from sklearn.metrics import accuracy_score
import gc

import gnezdilnice_plotters
import gnezdilnice_models
import gnezdilnice_dataloader
import gnezdilnice_utils
import gnezdilnice_common
import torch_pruning as tp
from compression.quantization import prepare_model_for_fusion_only, complete_quantization_process
from compression.pruning import prune_and_finetune_model
from gnezdilnice_utils import get_model_size
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import numpy as np

import copy
from collections import defaultdict

# def subset_dataset_dict(dataset, indices):
#     keys = ['data','label','wav','segment','buzz_type','location']
#     return {k: [dataset[k][i] for i in indices] if k in dataset else [] for k in keys}

def subset_dataset_dict(dataset, indices):
    keys = ['data', 'label', 'wav', 'segment', 'buzz_type', 'location']
    out = {}
    for k in keys:
        if k in dataset:
            out[k] = [dataset[k][i] for i in indices]
        else:
            # Fill missing keys to match the data length
            if k == 'buzz_type':
                out[k] = [''] * len(indices)
            elif k == 'location':
                out[k] = ['missing'] * len(indices)   # Fill with a placeholder string
            else:
                raise ValueError(f"Key {k} not found in dataset")
    return out

def stratified_sample_to_total(labels, target_total, rng):
    """Sample target_total items without replacement while preserving class ratios."""
    by_cls = defaultdict(list)
    for idx, y in enumerate(labels):
        by_cls[int(y)].append(idx)
    total = len(labels)
    # Compute target counts according to class ratios
    targets = {}
    acc = 0
    classes = list(by_cls.keys())
    for cls in classes[:-1]:
        ratio = len(by_cls[cls]) / total
        t = int(round(target_total * ratio))
        targets[cls] = min(t, len(by_cls[cls]))  # No replacement, so cap by original count
        acc += targets[cls]
    # Adjust total on the last class
    last_cls = classes[-1]
    targets[last_cls] = min(target_total - acc, len(by_cls[last_cls]))
    
    print("[DEBUG] target_total:", target_total)
    for cls in classes:
        print(f"[DEBUG] cls={cls}, orig={len(by_cls[cls])}, target={targets[cls]}")
    
    # Draw samples
    chosen = []
    for cls, idxs in by_cls.items():
        rng.shuffle(idxs)
        chosen.extend(idxs[:targets[cls]])
    rng.shuffle(chosen)
    
    # --- Post-sampling checks ---
    print(f"[DEBUG] chosen_total={len(chosen)} (expect {target_total})")
    from collections import Counter
    print(f"[DEBUG] chosen_class_dist={dict(Counter([labels[i] for i in chosen]))}")
    # --- End checks ---

    
    return chosen


class CELoss(torch.nn.Module):
    '''Cross-entropy loss that works with soft targets'''
    def __init__(self, num_classes):
        super(CELoss, self).__init__()
        self.num_classes = num_classes

    def forward(self, logits, target_ohe):
        pred = F.log_softmax(logits, dim=1)
        ce = -torch.sum(pred * target_ohe, dim = 1)
        return ce.mean()
    
class WeightedCELoss(torch.nn.Module):
    '''Weighted Cross-entropy loss for imbalanced classes'''
    def __init__(self, class_weights):
        super(WeightedCELoss, self).__init__()
        self.register_buffer('weights', torch.tensor(class_weights, dtype=torch.float32))
    
    def forward(self, logits, target_ohe):
        pred = F.log_softmax(logits, dim=1)
        ce = -torch.sum(pred * target_ohe * self.weights, dim=1)
        return ce.mean()


class KnowledgeDistillationLoss(torch.nn.Module):
    '''Knowledge Distillation Loss combining soft and hard targets'''
    def __init__(self, alpha=0.7, temperature=4.0, num_classes=2):
        super(KnowledgeDistillationLoss, self).__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce_loss = CELoss(num_classes=num_classes)
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')

    def forward(self, student_logits, teacher_logits, target_ohe):
        # Hard loss (student vs true labels)
        hard_loss = self.ce_loss(student_logits, target_ohe)
        
        # Soft loss (student vs teacher)
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = self.kl_loss(soft_student, soft_teacher) * (self.temperature ** 2)
        
        # Combined loss
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        return total_loss

        # kd_mse = F.mse_loss(student_logits / self.temperature, teacher_logits.detach() / self.temperature)
        # loss = 0.2*kd_mse + 0.8*hard_loss  
        # return loss
        
class step_counter_class():
    def __init__(self):
        self.count = 0
    def add(self):
        self.count +=1
        
def count_model_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class performance_metrics_class():
    def __init__(self):
        self.dict = {'steps':[],
                     'epochs':[],
                     'times':[],
                     'train_loss':[],
                     'train_accuracy':[],
                     'test_loss':[],
                     'test_accuracy':[],
                     'test_specificity':[],
                     'test_sensitivity':[],
                     'test_precision':[],
                     'test_recall':[],
                     'test_f1':[],
                     'test_rocauc':[],
                     'model_optimization':{},
                     'model_sizes':{},
                     'teacher_results':{},  # Teacher model results (when using KD)
                     'cross_dataset_results':{}  # Cross-dataset evaluation results
                        }
    def add(self, string, value):
        self.dict[string].append(value)
    
    def add_model_result(self, stage, metrics_dict, size_mb=None, num_params=None):
        """Add model optimization results and size information simultaneously"""
        self.dict['model_optimization'][stage] = metrics_dict
        if size_mb is not None and num_params is not None:
            self.dict['model_sizes'][stage] = {
                'size_mb': size_mb,
                'num_params': num_params
            }
        
def train_model(args, datasets, device):
    gnezdilnice_common.print_training_header(args, "MODEL")
    print(f'\tNumber of epochs: {args.num_epochs}')
    print(f'\tBatch size: {args.batch_size}')
    print(f'\tMax learning rate: {args.lr_max}')
    print(f'\tUse learning rate scheduler: {args.use_sched}')
    print(f'\tOptimizer: Adam')
    print(f'\tDepth: {args.depth}')
    
    # Fix the random seeds for reproduction purposes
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

    train_loader = data_loader.run(mode='train')
    test_loader = data_loader.run(mode='test')
    
    # Initialize individual test loaders for multiple datasets
    individual_test_loaders = gnezdilnice_common.prepare_individual_dataset_loaders(test_loader, datasets, args)
    
    # Initialize cross-dataset loaders if specified
    cross_test_loaders = gnezdilnice_common.prepare_cross_dataset_loaders(args)
    
    # Print out the train and test data loaders properties
    gnezdilnice_common.print_dataset_statistics(train_loader, test_loader)

    # initialize the model
    torch.manual_seed(args.seed_fix) # set the initial weights with fixed seed
    if args.model == 'resnet9':
        model = gnezdilnice_models.ResNet9(num_classes = 2, quantize=args.quantize)
    elif args.model == 'beenettiny':
        model = gnezdilnice_models.BeeNetTinyModel(num_classes = 2, quantize=args.quantize)
    elif args.model == 'beenet':
        model = gnezdilnice_models.BeeNetModel(num_classes = 2, quantize=args.quantize)
    elif args.model == 'beenetnormal':
        model = gnezdilnice_models.BeeNetNormalModel(num_classes = 2, quantize=args.quantize)
    elif args.model == 'beenet1d':
        model = gnezdilnice_models.BeeNet1DModel(num_classes = 2, quantize=args.quantize)
    elif args.model == 'mobilenetv2':
        model = gnezdilnice_models.MobileNetV2Model(num_classes = 2, quantize=args.quantize, width_mult=args.width_mult)
    elif args.model == 'shufflenetv2':
        model = gnezdilnice_models.ShuffleNetV2Model(num_classes = 2, quantize=args.quantize)
    else:
        raise ValueError(f"Unsupported model: {args.model}")
    model = nn.DataParallel(model) # sets to all available cuda devices
    model.to(device)      
    print(f'\tModel parameters count: {count_model_parameters(model)}')

    # calculate the number of steps
    args.num_steps = args.num_epochs*(len(train_loader.dataset)//args.batch_size)
    print(f'\tNumber of steps (calculated): {args.num_steps}')
    
    # Process for knowledge distillation
    teacher_model = None
    if args.kd and args.model == args.student_model:
        print(f'\n=== Step 1: Training Teacher Model ({args.teacher_model}) ===')
        
        # Initialize teacher model
        torch.manual_seed(args.seed_fix)
        if args.teacher_model == 'resnet9':
            teacher_model = gnezdilnice_models.ResNet9(num_classes=2, quantize=args.quantize)
        elif args.teacher_model == 'beenettiny':
            teacher_model = gnezdilnice_models.BeeNetTinyModel(num_classes=2, quantize=args.quantize)
        elif args.teacher_model == 'mobilenetv2':
            teacher_model = gnezdilnice_models.MobileNetV2Model(num_classes=2, quantize=args.quantize, width_mult=args.width_mult)
        else:
            raise ValueError(f"Unsupported teacher model: {args.teacher_model}")
        
        teacher_model = nn.DataParallel(teacher_model)
        teacher_model.to(device)
        print(f'\tTeacher model parameters: {count_model_parameters(teacher_model)}')
        
        # Optimizer and scheduler for teacher model
        teacher_optimizer = torch.optim.Adam(params=teacher_model.parameters(), lr=args.lr_max, weight_decay=args.weight_decay)
        if args.use_sched:
            teacher_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=teacher_optimizer, max_lr=args.lr_max, total_steps=args.num_steps)
        else:
            teacher_scheduler = None
        
        teacher_step_counter = step_counter_class()
        teacher_criterion = CELoss(num_classes=2)
        
        # Teacher model training loop
        print('->Teacher Training START<-')
        for epoch in range(1, args.num_epochs + 1):
            train_epoch(args, teacher_model, train_loader, device, teacher_optimizer, teacher_scheduler, 
                       teacher_criterion, epoch, teacher_step_counter)
        
        # Set teacher model to evaluation mode
        teacher_model.eval()
        print('Teacher model training completed.')
        
        print(f'\n=== Step 2: Training Student Model ({args.student_model}) with Knowledge Distillation ===')
    
    # initialize the criterion
    if teacher_model is not None:
        criterion = KnowledgeDistillationLoss(alpha=args.kd_alpha, temperature=args.kd_temperature, num_classes=2)
        print(f'Using Knowledge Distillation Loss (alpha={args.kd_alpha}, temperature={args.kd_temperature})')
    else:
        criterion = WeightedCELoss(class_weights=args.class_weights)
        criterion = criterion.to(device)
    
    # initialize the optimizer
    optimizer = torch.optim.Adam(params = model.parameters(), lr = args.lr_max, weight_decay = args.weight_decay)
    # initialize the scheduler
    if args.use_sched:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer = optimizer, max_lr = args.lr_max, total_steps = args.num_steps) #COMMENT
        #scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer = optimizer, milestones=[int(args.num_steps*0.3),int(args.num_steps*0.8)], gamma=0.1)
    else: 
        scheduler = None #COMMENT
    # initialize the step counter
    step_counter = step_counter_class()
    # initialize performance metric tracker
    performance = performance_metrics_class()
    
    # Record teacher model results (after performance is initialized)
    if teacher_model is not None and args.split != 'alltrain':  # Only when test data is available
        teacher_size_mb, teacher_params = get_model_size(teacher_model, "teacher_model")
        teacher_metrics = {}
        evaluate_deep_learning_model(teacher_model, test_loader, device, teacher_criterion, result_storage=teacher_metrics, threshold=args.threshold, class_weights=args.class_weights)
        performance.add_model_result('teacher', teacher_metrics, teacher_size_mb, teacher_params)
    
    times = []
    lr_per_step = []
    step_saver = [] # used for variables that are saved every epoch
    epoch_plot = np.linspace(1, args.num_epochs, 28).astype('int') #51 #args.num_epochs+1
    epoch_plot = np.array(list(set(epoch_plot)))
    print(f'Number of plot epochs:', len(epoch_plot))
    if teacher_model is not None:
        print('->Student Training with Knowledge Distillation START<-')
    else:
        print('->Training START<-')
    args.depth = 0
    for epoch in range(1, args.num_epochs + 1):
        time_start_epoch = time.time()
        
        # Train the model for one epoch
        loss_train_epoch, acc_train_epoch, lr_per_step_epoch = train_epoch(args, 
                                                                            model, 
                                                                            train_loader,
                                                                            device,
                                                                            optimizer, 
                                                                            scheduler, 
                                                                            criterion, 
                                                                            epoch, 
                                                                            step_counter,
                                                                            teacher_model)
        step_saver.append(step_counter.count)
        lr_per_step = lr_per_step + lr_per_step_epoch
        
        if epoch in epoch_plot:
            performance.add('epochs', epoch)
            performance.add('steps', step_counter.count)
            print(f'Plotting @ Epoch={epoch}, Step={step_counter.count}')
            # Train data accuracy
            performance.add('train_loss', loss_train_epoch)
            performance.add('train_accuracy', acc_train_epoch)
            ### Plots:
            if args.split == 'alltrain':
                # train and test accuracies vs epoch
                gnezdilnice_plotters.plot_train_test_acc(performance.dict['train_accuracy'], [0]*len(performance.dict['steps']), performance.dict['steps'], RESULTS_ARGS)
                # train and test losses vs epoch
                gnezdilnice_plotters.plot_train_test_loss(performance.dict['train_loss'], [0]*len(performance.dict['steps']), performance.dict['steps'], RESULTS_ARGS)
            else: 
                # Test data accuracy
                evaluate_deep_learning_model(model, test_loader, device, criterion, result_storage=performance, epoch=epoch, threshold=args.threshold, class_weights=args.class_weights)
                print('\tMean test loss per epoch: {:.6f}'.format(performance.dict['test_loss'][-1]))
                # train and test accuracies vs epoch
                gnezdilnice_plotters.plot_train_test_acc(performance.dict['train_accuracy'], performance.dict['test_accuracy'], performance.dict['steps'], RESULTS_ARGS)
                # train and test losses vs epoch
                gnezdilnice_plotters.plot_train_test_loss(performance.dict['train_loss'], performance.dict['test_loss'], performance.dict['steps'], RESULTS_ARGS)
            # learning rate vs batch
            gnezdilnice_plotters.plot_lr_per_step(lr_per_step, RESULTS_ARGS, show = False)
            
        times.append(time.time()-time_start_epoch)
        if epoch in epoch_plot:
            # times vs epoch
            performance.add('times', np.sum(times))
            gnezdilnice_plotters.plot_times(times, step_saver, RESULTS_ARGS, show = False)
        # Save performance dict
        if epoch in epoch_plot:
            DICT = os.path.join(RESULTS_ARGS, f'performance.pkl')
            gnezdilnice_utils.save_dict(performance.dict, DICT)
    
    print('Finished Training')
    MODEL = os.path.join(RESULTS_ARGS, 'model.pth')
    torch.save(model.state_dict(), MODEL)
    
    stage_name = 'student_kd' if args.kd else 'original'
    
    model_size_mb, model_params = get_model_size(model, "trained_model")
    if args.split != 'alltrain' and len(performance.dict['test_accuracy']) > 0:
        # Get threshold results from performance dict if available (multiple thresholds)
        if 'threshold_results' in performance.dict and performance.dict['threshold_results']:
            # Multiple thresholds: pass all threshold results
            trained_metrics = performance.dict['threshold_results']
        else:
            # Single threshold: backward compatible - wrap in threshold structure
            trained_metrics = {
                f'threshold_{args.threshold[0] if isinstance(args.threshold, list) else args.threshold}': {
                    'accuracy': performance.dict['test_accuracy'][-1],
                    'loss': performance.dict['test_loss'][-1],
                    'specificity': performance.dict['test_specificity'][-1],
                    'sensitivity': performance.dict['test_sensitivity'][-1],
                    'f1': performance.dict['test_f1'][-1],
                    'precision': performance.dict['test_precision'][-1],
                    'recall': performance.dict['test_recall'][-1],
                    'rocauc': performance.dict['test_rocauc'][-1]
                }
            }
        
        performance.add_model_result(stage_name, trained_metrics, model_size_mb, model_params)
        
    # Individual dataset evaluation and cross-dataset evaluation (after training completion)
    gnezdilnice_utils.evaluate_all_datasets(
        model, individual_test_loaders, cross_test_loaders, device, evaluate_deep_learning_model,
        performance, stage_name, criterion=criterion, threshold=args.threshold, class_weights=args.class_weights
    )
    
    # ② If quantization is also to be done, do 'fuse' first
    if args.quantize == "int8" or args.quantize == "int4":
        print("=== Preparing model fusion for quantization ===")
        model = prepare_model_for_fusion_only(model, args.model)
    
    # ③ Execute pruning
    if args.pruning:
        print("=== Starting Pruning Process ===")
        model = prune_and_finetune_model(model, train_loader, device, args)
        
        pruned_metrics = {}
        if args.split != 'alltrain':  # Only when test data is available
            evaluate_deep_learning_model(model, test_loader, device, criterion, result_storage=pruned_metrics, threshold=args.threshold, class_weights=args.class_weights)
        pruned_size_mb, pruned_params = get_model_size(model, "pruned_model")
        
        # Determine stage name based on whether fine-tuning is performed
        if args.finetune_epochs > 0:
            stage_name = 'finetuned'
        else:
            stage_name = 'pruned'
        
        # pruned_metrics is already in the correct threshold structure from evaluate_deep_learning_model
        performance.add_model_result(stage_name, pruned_metrics, pruned_size_mb, pruned_params)
        
        gnezdilnice_utils.evaluate_all_datasets(
            model, individual_test_loaders, cross_test_loaders, device, evaluate_deep_learning_model,
            performance, stage_name, criterion=criterion, threshold=args.threshold, class_weights=args.class_weights
        )
        
        PRUNED_MODEL = os.path.join(RESULTS_ARGS, 'model_pruned.pth')
        torch.save(model.state_dict(), PRUNED_MODEL)
        PRUNED_FULL = os.path.join(RESULTS_ARGS, 'model_pruned_full.pth')
        torch.save(model, PRUNED_FULL)
        print(f'Pruned model saved: {PRUNED_MODEL}')
    
    # ④ Execute quantization
    if args.quantize == "int8" or args.quantize == "int4":
        print("=== starting Quantization Process ===")
        quantized_model = complete_quantization_process(model, train_loader, device, args)
        
        suffix = "pruned_quantized" if args.pruning else "quantized"
        QUANTIZED_MODEL = os.path.join(RESULTS_ARGS, f'model_{suffix}.pth')
        torch.save(quantized_model.state_dict(), QUANTIZED_MODEL)
        QUANTIZED_FULL = os.path.join(RESULTS_ARGS, f'model_{suffix}_full.pth')
        torch.save(quantized_model, QUANTIZED_FULL)
        print(f'Quantized model saved: {QUANTIZED_MODEL}')
        

        if args.split != 'alltrain':
            quantized_metrics = {}
            evaluate_deep_learning_model(quantized_model, test_loader, device, criterion, use_cpu=True, result_storage=quantized_metrics, threshold=args.threshold, class_weights=args.class_weights)
            quantized_size_mb, quantized_params = get_model_size(quantized_model, "quantized_model")
            
            suffix = "pruned_quantized" if args.pruning else "quantized"
            # quantized_metrics is already in the correct threshold structure from evaluate_deep_learning_model
            performance.add_model_result(suffix, quantized_metrics, quantized_size_mb, quantized_params)
        
        gnezdilnice_utils.evaluate_all_datasets(
            quantized_model, individual_test_loaders, cross_test_loaders, device, evaluate_deep_learning_model,
            performance, suffix, use_cpu=True, criterion=criterion, threshold=args.threshold, class_weights=args.class_weights
        )
        
        quantized_size_mb, quantized_params = get_model_size(quantized_model, "quantized_model")

    
    # ⑤ Export to CSV
    if not (args.split == 'alltrain' and (not cross_test_loaders)):  # Only when test data is available
        gnezdilnice_utils.export_final_results_to_csv(performance, args, RESULTS_ARGS)
    
    for variable in [criterion, optimizer, scheduler, model]:
        del variable
    gc.collect()
    with torch.no_grad():
        torch.cuda.empty_cache()
    return
    
def train_epoch(args, model, train_loader, device, optimizer, scheduler, criterion, epoch, step_counter, teacher_model=None):
    model.train()
    if teacher_model is not None:
        teacher_model.eval()  # Teacher model in evaluation mode

    print(f'Step [{step_counter.count+1}/{args.num_steps}]')
    loss_per_batch = []
    lr_per_step = []
    pred_target_arr = [[], []]
    torch.manual_seed(args.seed_fix*635410 + step_counter.count) # this is here as some other methods (measure_test_accuracy()...) call into the pseudo-RNG and changes the order of training data of the next step
    if args.split == 'alltrain': # if all data is used for training, we have to shuffle based on seed_data, otherwise we always get the same result
        torch.manual_seed(args.seed_data*635410 + step_counter.count)
    for batch_idx, (data, target, buzztype, wav, segment, location) in enumerate(train_loader):
        data = data.to(device)
        target_ohe = F.one_hot(target, 2).float()
        target_ohe = target_ohe.to(device)
        
        # Mixup data (or not)
        #data, target_ohe, mix_indices, cut = mixup_data.mixup_data(args, data, target_ohe, frames, wav, step_counter, model, device)
        # Send through the model
        student_output = model(data)
        args.depth = 0 # reset in case we use 'latent-cutmix'
        
        # Process for knowledge distillation
        if teacher_model is not None:
            with torch.no_grad():
                teacher_output = teacher_model(data)
            loss = criterion(student_output, teacher_output, target_ohe)  # KD loss
        else:
            loss = criterion(student_output, target_ohe)  # Normal loss

        loss_per_batch.append(loss.item())
        pred = student_output.max(1, keepdim=True)[1]  # get the index of the max log-probability
        target = target_ohe.max(1, keepdim=True)[1] # reverse ohe
        for pred_i, target_i in zip(pred, target):
            pred_target_arr[0].append(pred_i.item())
            pred_target_arr[1].append(target_i.item())
        
        loss.backward()
        if args.grad_clip:
            nn.utils.clip_grad_value_(parameters = model.parameters(), clip_value = args.grad_clip)
            
        learning_rate = optimizer.param_groups[0]['lr']
        lr_per_step.append(learning_rate)
        
        torch.cuda.manual_seed_all(args.seed_fix) # SGD optimizer is non-deterministic, that's why we fix the seed
        optimizer.step()
        optimizer.zero_grad()
        if args.use_sched:
            scheduler.step() #COMMENT

        if teacher_model is not None:
            for var in [data, target_ohe, student_output, teacher_output, target]:
                var.cpu().detach()
                del var
        else:
            for var in [data, target_ohe, student_output, target]:
                var.cpu().detach()
                del var
        
        step_counter.add()
        if not step_counter.count < args.num_steps:
            print(f'Training loop was stopped: epoch {epoch}, step {step_counter.count}')
            break
            
    acc_network = accuracy_score(pred_target_arr[0], pred_target_arr[1])*100
    return np.average(loss_per_batch), acc_network, lr_per_step


def evaluate_deep_learning_model(model, test_loader, device, criterion, use_cpu=False, result_storage=None, epoch=None, threshold=0.5, class_weights=[1.0, 1.0]):
    """Unified accuracy evaluation function for deep learning models (CPU/GPU support, performance/dict support)
    
    Args:
        threshold: Can be a single float value or a list of float values for multiple threshold evaluation
    """
    from collections import Counter

    model.eval()
    
    test_data_size = len(test_loader.dataset)
    print(f'Evaluating model on {test_data_size} test segments')
    
    # Convert threshold to list if single value
    thresholds = threshold if isinstance(threshold, list) else [threshold]
    print(f'Evaluating with threshold(s): {thresholds}')
    
    eval_criterion = WeightedCELoss(class_weights=class_weights)
    eval_criterion = eval_criterion.to(device)
    if use_cpu:
        eval_criterion = eval_criterion.cpu()
    else:
        eval_criterion = eval_criterion.to(device)
   
    # Collect prediction probabilities and targets (threshold-independent)
    losses_all = 0
    pred_probas_arr = []
    targets_arr = []
    
    with torch.no_grad():
        for data, target, _, _, _, _ in test_loader:
            if use_cpu:
                data = data.cpu()  # For quantized model
                target_ohe = F.one_hot(target, 2)
            else:
                data = data.to(device)
                target_ohe = F.one_hot(target, 2)
                target_ohe = target_ohe.to(device)
            
            size = data.shape[0]
            output = model(data)

            # Calculate loss using evaluation criterion
            loss = eval_criterion(output, target_ohe)
            losses_all += loss.item()*size

            # Get prediction probabilities
            pred_proba = F.softmax(output, dim=1).cpu().detach().numpy()
            target = target_ohe.max(1, keepdim=True)[1].cpu().detach().numpy()

            for pred_proba_i, target_i in zip(pred_proba, target):
                pred_probas_arr.append(pred_proba_i)
                targets_arr.append(target_i.item())
                
            # Release cuda memory (only when using GPU)
            if not use_cpu:
                for var in [data, target_ohe, output]:
                    var.cpu().detach()
                    del var

    loss_total = losses_all/len(test_loader.dataset)
    pred_probas_arr = np.array(pred_probas_arr)
    
    # Calculate metrics for each threshold
    threshold_results = {}
    for thresh in thresholds:
        # Apply threshold to get predictions
        preds_arr = (pred_probas_arr[:, 1] > thresh).astype(int)
        
        # Calculate metrics
        acc_network = accuracy_score(targets_arr, preds_arr)*100
        
        # Specificity and sensitivity
        tn, fp, fn, tp = confusion_matrix(targets_arr, preds_arr, labels=[0,1]).ravel()
        specificity = tn / (tn+fp) * 100
        sensitivity = tp / (tp+fn) * 100
        
        # Precision, recall, f1
        f1 = f1_score(targets_arr, preds_arr, zero_division=0)
        precision = precision_score(targets_arr, preds_arr, zero_division=0)
        recall = recall_score(targets_arr, preds_arr, zero_division=0)
        rocauc = roc_auc_score(targets_arr, pred_probas_arr[:, 1])
        
        # Store results with threshold key
        threshold_key = f'threshold_{thresh}'
        threshold_results[threshold_key] = {
            'accuracy': acc_network,
            'loss': loss_total,
            'specificity': specificity,
            'sensitivity': sensitivity,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'rocauc': rocauc
        }
        
        print(f'  {threshold_key}: Acc={acc_network:.2f}%, Sensitivity={sensitivity:.2f}%, Specificity={specificity:.2f}%, F1={f1:.4f}')
    
    # Store results
    if result_storage is not None:
        if len(thresholds) == 1:
            # Single threshold: backward compatible behavior
            threshold_key = f'threshold_{thresholds[0]}'
            metrics = threshold_results[threshold_key]
            
            if hasattr(result_storage, 'add'):
                result_storage.add('test_accuracy', metrics['accuracy'])
                result_storage.add('test_loss', metrics['loss'])
                result_storage.add('test_specificity', metrics['specificity'])
                result_storage.add('test_sensitivity', metrics['sensitivity'])
                result_storage.add('test_f1', metrics['f1'])
                result_storage.add('test_precision', metrics['precision'])
                result_storage.add('test_recall', metrics['recall'])
                result_storage.add('test_rocauc', metrics['rocauc'])
            else:
                # For dict storage, store with threshold structure
                result_storage.update(threshold_results)
        else:
            # Multiple thresholds: store all threshold results
            if hasattr(result_storage, 'add'):
                # For performance_metrics_class, use first threshold for backward compatibility (for plots)
                first_key = f'threshold_{thresholds[0]}'
                result_storage.add('test_accuracy', threshold_results[first_key]['accuracy'])
                result_storage.add('test_loss', threshold_results[first_key]['loss'])
                result_storage.add('test_specificity', threshold_results[first_key]['specificity'])
                result_storage.add('test_sensitivity', threshold_results[first_key]['sensitivity'])
                result_storage.add('test_f1', threshold_results[first_key]['f1'])
                result_storage.add('test_precision', threshold_results[first_key]['precision'])
                result_storage.add('test_recall', threshold_results[first_key]['recall'])
                result_storage.add('test_rocauc', threshold_results[first_key]['rocauc'])
                # Also store all threshold results in dict for later use
                if 'threshold_results' not in result_storage.dict:
                    result_storage.dict['threshold_results'] = {}
                result_storage.dict['threshold_results'].update(threshold_results)
            else:
                # For dict storage, store all threshold results
                result_storage.update(threshold_results)
    
    return
