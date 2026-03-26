#!/usr/bin/env python3
"""
Script to average experimental results for each seed
Process all experiment folders under results/
"""

import pandas as pd
import os
from pathlib import Path
import glob
import sys

def extract_experiment_parameters(folder_name):
    """
    Extract cross and split parameters from folder name
    
    Args:
        folder_name (str): Experiment folder name
        
    Returns:
        dict: {'cross': value_or_None, 'split': value_or_None}
        
    Example: 'gnezdilnice_beenetnormal_base_cross=bande_cmrlji_dahlbomii_ohio_split=alltrain_...' 
        -> {'cross': 'bande_cmrlji_dahlbomii_ohio', 'split': 'alltrain'}
    """
    params = {'cross': None, 'split': None}
    
    # Extract cross parameter
    if 'cross=' in folder_name:
        cross_part = folder_name.split('cross=')[1]
        # Get up to next parameter
        if '_split=' in cross_part:
            cross_value = cross_part.split('_split=')[0]
        elif '_fnt=' in cross_part:
            cross_value = cross_part.split('_fnt=')[0]
        elif '_high=' in cross_part:
            cross_value = cross_part.split('_high=')[0]
        elif '_epochs=' in cross_part:
            cross_value = cross_part.split('_epochs=')[0]
        else:
            # Up to first _ if no other parameter found
            cross_value = cross_part.split('_')[0] if '_' in cross_part else cross_part
        
        # Convert to None if cross is none
        params['cross'] = cross_value if cross_value.lower() != 'none' else None
    
    # Extract split parameter
    if 'split=' in folder_name:
        split_part = folder_name.split('split=')[1]
        # Get up to next parameter
        if '_fnt=' in split_part:
            split_value = split_part.split('_fnt=')[0]
        elif '_high=' in split_part:
            split_value = split_part.split('_high=')[0]
        elif '_epochs=' in split_part:
            split_value = split_part.split('_epochs=')[0]
        else:
            split_value = split_part.split('_')[0] if '_' in split_part else split_part
        
        params['split'] = split_value
    
    return params

def process_csv_file(experiment_path, input_filename, output_filename, allow_missing=False):
    """
    Average results for each seed for specified CSV file
    
    Args:
        experiment_path (Path): Experiment folder path
        input_filename (str): Input CSV filename
        output_filename (str): Output CSV filename
        allow_missing (bool): Whether to skip if file doesn't exist
    
    Returns:
        bool: Whether processing was successful
    """
    output_file = experiment_path / output_filename
    
    if output_file.exists():
        output_file.unlink()
        print(f"    -> Deleted existing {output_filename}")
    
    seed_folders = sorted(experiment_path.glob("seed_data_*"))
    
    if not seed_folders:
        print(f"    -> Skip: No seed_data_* folders found")
        return False
    
    print(f"    -> Found {len(seed_folders)} seed folders ({input_filename})")
    
    # Load CSV file for each seed
    dataframes = []
    valid_seeds = []
    
    for seed_folder in seed_folders:
        csv_file = seed_folder / input_filename
        
        if not csv_file.exists():
            if allow_missing:
                # Skip if file doesn't exist
                print(f"      Skip: {csv_file} not found")
                continue
            else:
                print(f"      Warning: {csv_file} not found")
                raise FileNotFoundError(f"{csv_file} not found")
                
        try:
            df = pd.read_csv(csv_file)
            # Extract seed number (seed_data_1 -> 1)
            seed_num = int(seed_folder.name.split('_')[-1])
            df['seed'] = seed_num
            dataframes.append(df)
            valid_seeds.append(seed_num)
        except Exception as e:
            print(f"      Error: Failed to load {csv_file}: {e}")
            if allow_missing:
                continue
            else:
                raise e
    
    if not dataframes:
        print(f"    -> Error: No valid {input_filename} files found")
        return False
    
    print(f"    -> Successfully loaded {len(dataframes)} {input_filename} files (seeds: {valid_seeds})")
    
    all_data = pd.concat(dataframes, ignore_index=True)
    
    # Identify numeric columns (excluding stage, model_type, seed)
    categorical_cols = ['stage', 'model_type', 'seed', 'training_dataset', 'evaluation_dataset', 'dataset', 'threshold']
    categorical_cols = [col for col in categorical_cols if col in all_data.columns]
    numeric_cols = [col for col in all_data.columns if col not in categorical_cols]
    
    print(f"    -> Numeric columns: {numeric_cols}")
    
    # Dynamically determine grouping columns based on CSV file type
    if 'training_dataset' in all_data.columns and 'evaluation_dataset' in all_data.columns:
        # For cross_dataset_results.csv: Average for each dataset combination
        group_cols = ['stage', 'model_type', 'training_dataset', 'evaluation_dataset']
        grouping_label = "cross_dataset_results.csv"
    elif 'dataset' in all_data.columns:
        group_cols = ['stage', 'model_type', 'dataset']
        grouping_label = "individual_dataset_results.csv"
    else:
        group_cols = ['stage', 'model_type']
        grouping_label = "model_optimization_results.csv"
    
    if 'threshold' in all_data.columns:
        group_cols.append('threshold')
    
    print(f"    -> Grouping columns: {group_cols} ({grouping_label})")
    
    grouped = all_data.groupby(group_cols)[numeric_cols]
    
    means = grouped.mean()
    stds = grouped.std()
    counts = grouped.count()
    
    result = means.copy()
    
    # Add standard deviation columns
    for col in numeric_cols:
        result[f"{col}_std"] = stds[col]
        result[f"{col}_count"] = counts[col]
    
    result = result.reset_index()
    
    result['num_seeds'] = len(valid_seeds)
    result['seeds_used'] = str(valid_seeds)
    
    try:
        result.to_csv(output_file, index=False)
        print(f"    -> Success: Saved to {output_file}")
        print(f"    -> Result: {len(result)} rows of data")
        return True
    except Exception as e:
        print(f"    -> Error: Failed to save: {e}")
        raise e

def process_experiment_folder(experiment_path):
    """
    Average results for each seed for single experiment folder
    
    Args:
        experiment_path (Path): Experiment folder path
    
    Returns:
        bool: Whether processing was successful
    """
    print(f"Processing: {experiment_path.name}")
    
    params = extract_experiment_parameters(experiment_path.name)
    print(f"  -> Cross parameter: {params['cross']}")
    print(f"  -> Split parameter: {params['split']}")
    
    # Process model_optimization_results.csv
    success_model = True
    if params['split'] == 'alltrain':
        print(f"  -> Skip Model optimization processing (split=alltrain)")
    else:
        print(f"  -> Processing Model optimization results...")
        success_model = process_csv_file(experiment_path, "model_optimization_results.csv", "averaged_model_optimization_results.csv", allow_missing=False)
    
    # Process cross_dataset_results.csv (only if cross is not None)
    success_cross = True
    if params['cross'] is not None:
        print(f"  -> Processing Cross dataset results...")
        success_cross = process_csv_file(experiment_path, "cross_dataset_results.csv", "averaged_cross_dataset_results.csv", allow_missing=False)
    else:
        print(f"  -> Skip Cross dataset processing (cross={params['cross']})")
    
    # Process individual_dataset_results.csv
    print(f"  -> Processing Individual dataset results...")
    success_individual = process_csv_file(experiment_path, "individual_dataset_results.csv", "averaged_individual_dataset_results.csv", allow_missing=True)
    
    return success_model and success_cross and success_individual  # Added success_individual


def main():
    """Main processing"""
    results_dir = Path("/home/yagiryo/jsi/Acoustic-Monitoring-of-Solitary-Bee-Activity-at-Nesting-Boxes-Paper/results/final")
    
    if not results_dir.exists():
        print(f"Error: {results_dir} not found")
        sys.exit(1)
    
    experiment_folders = [d for d in results_dir.iterdir() if d.is_dir()]
    
    if not experiment_folders:
        print("Error: No experiment folders found")
        sys.exit(1)
    
    print(f"=== Starting seed result averaging process ===")
    print(f"Number of target folders: {len(experiment_folders)}")
    print()
    
    success_count = 0
    skip_count = 0
    error_count = 0
    
    for experiment_folder in sorted(experiment_folders):
        try:
            model_output_file = experiment_folder / "averaged_model_optimization_results.csv"
            cross_output_file = experiment_folder / "averaged_cross_dataset_results.csv"
            
            params = extract_experiment_parameters(experiment_folder.name)
            
            # skip_model = model_output_file.exists() or params['split'] == 'alltrain'
            # skip_cross = cross_output_file.exists() or params['cross'] is None
            skip_model = params['split'] == 'alltrain'
            skip_cross = params['cross'] is None
            
            if skip_model and skip_cross:
                skip_count += 1
                print(f"Skip: {experiment_folder.name} (results already exist or not target)")
                continue
                
            if process_experiment_folder(experiment_folder):
                success_count += 1
            else:
                error_count += 1
        except Exception as e:
            error_count += 1
            print(f"Error: Error occurred while processing {experiment_folder.name}: {e}")
            # Continue processing other folders even if error occurs
            continue
    
    print("=== Processing complete ===")
    print(f"Success: {success_count}")
    print(f"Skip: {skip_count}")
    print(f"Error: {error_count}")
    print(f"Total: {len(experiment_folders)}")

if __name__ == "__main__":
    main()
