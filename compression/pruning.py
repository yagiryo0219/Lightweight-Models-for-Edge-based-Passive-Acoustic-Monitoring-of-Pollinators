import torch
import torch.nn as nn
import torch.quantization
import torch_pruning as tp
import torch.nn.functional as F
from gnezdilnice_utils import get_model_size


def prune_and_finetune_model(model, train_loader, device, args):
    """Pruning + fine-tuning using torch_pruning (evaluation performed in gnezdilnice_train.py)"""
    print("=== Starting Pruning ===")
    
    # Remove DataParallel wrapper
    if isinstance(model, nn.DataParallel):
        model = model.module
    
    # Move to device for pruning
    model.to(device)
    model.eval()
    
    original_size_mb, original_params = get_model_size(model, "original_model")
    
    # Prepare example_inputs: Input shape expected by ResNet9 (batch_size=1, channels=1, height=128, width=128)
    # Dummy input required for torch_pruning to analyze model structure
    example_inputs = torch.randn(1, 1, 128, 128).to(device)
    
    if args.pruning_importance == "L1":
        importance = tp.importance.MagnitudeImportance(p=1)  # L1 norm
    elif args.pruning_importance == "L2":
        importance = tp.importance.MagnitudeImportance(p=2)  # L2 norm
    else:
        raise ValueError(f"Unsupported pruning importance: {args.pruning_importance}")
    
    print(f"Using {args.pruning_importance} importance with pruning ratio: {args.pruning_ratio}")
    
    # Call pruner with latest signature
    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs=example_inputs,
        importance=importance,
        pruning_ratio=args.pruning_ratio, 
        global_pruning=True,
        round_to=4,
    )
    
    # Execute pruning
    pruner.step()
    pruned_params = tp.utils.count_params(model)
    pruned_size_mb, _ = get_model_size(model, "pruned_model")
    print(f"After pruning: {pruned_size_mb:.2f}kB, {pruned_params:,} parameters")
    print(f"Parameter reduction: {(1 - pruned_params/original_params)*100:.1f}%")
    
    # Fine-tuning
    if args.finetune_epochs > 0:
        print(f"Starting fine-tuning for {args.finetune_epochs} epochs")
        model = finetune_pruned_model(model, train_loader, device, args)
    
    return model

def finetune_pruned_model(model, train_loader, device, args):
    from gnezdilnice_train import CELoss
    """Fine-tuning after pruning"""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.finetune_lr)
    criterion = CELoss(num_classes=2)
    
    print(f"Fine-tuning with learning rate: {args.finetune_lr}")
    
    for epoch in range(args.finetune_epochs):
        total_loss = 0
        batch_count = 0
        
        for batch_idx, (data, target, _, _, _, _) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            target_ohe = F.one_hot(target, 2).float()
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target_ohe)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1
        
        avg_loss = total_loss / batch_count
        print(f"Fine-tune epoch {epoch+1}/{args.finetune_epochs}, Loss: {avg_loss:.4f}")
    
    model.eval()
    return model
