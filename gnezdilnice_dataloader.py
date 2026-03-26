import os
import torch
from torch.utils.data import Dataset, DataLoader
import random
import numpy as np
import random
import pandas as pd

import gnezdilnice_utils

class dataset_gnezdilnice(Dataset):
    def __init__(self, dataset, split, method, faint_bool, high_bool, mode, seed_data, transform):
        self.dataset = dataset
        self.split = split
        self.method = method
        self.faint_bool = faint_bool
        self.high_bool = high_bool
        self.mode = mode
        self.seed_data = seed_data
        self.transform = transform
        
        self.data = np.array(self.dataset['data'])
        self.label = np.array(self.dataset['label'])
        self.wav = np.array(self.dataset['wav'])
        self.segment = np.array(self.dataset['segment'])
        if 'buzz_type' in self.dataset:
            self.buzztype = np.array(self.dataset['buzz_type'], dtype=object)
        else:
            # Set default value for bande_spectrogram
            self.buzztype = np.array([''] * len(self.dataset['data']), dtype=object)

        if 'location' in self.dataset:
            self.location = np.array(self.dataset['location'])
        else:
            # Set default value for bande_spectrogram
            self.location = np.array([1] * len(self.dataset['data']))
        
        # to prevent TypeError
        self.buzztype[self.buzztype==None] = ''
                
        if not self.faint_bool:
            # Remove faint buzzes
            indices = [i for i, d in enumerate(self.buzztype) if d not in ['faint', 'faint_long']]
            self.data = self.data[indices]
            self.label = self.label[indices]
            self.buzztype = self.buzztype[indices]
            self.wav = self.wav[indices]
            self.segment = self.segment[indices]
            self.location = self.location[indices]    
        if not self.high_bool:
            # Remove faint buzzes
            indices = [i for i, d in enumerate(self.buzztype) if d not in ['high', 'high_long']]
            self.data = self.data[indices]
            self.label = self.label[indices]
            self.buzztype = self.buzztype[indices]
            self.wav = self.wav[indices]
            self.segment = self.segment[indices]
            self.location = self.location[indices]
            
        if self.split == 'alltrain':
            # Select train data (all)
            self.data_train = self.data
            self.label_train = self.label
            self.buzztype_train = self.buzztype
            self.wav_train = self.wav
            self.segment_train = self.segment
            self.location_train = self.location
            # Select test data (empty)
            self.data_test = np.array([])
            self.label_test = np.array([])
            self.buzztype_test = np.array([])
            self.wav_test = np.array([])
            self.segment_test = np.array([])
            self.location_test = np.array([])
        elif self.split == 'alltest':
            # Select test data (all)
            self.data_test = self.data
            self.label_test = self.label
            self.buzztype_test = self.buzztype
            self.wav_test = self.wav
            self.segment_test = self.segment
            self.location_test = self.location
            # Select test data (empty)
            self.data_train = np.array([])
            self.label_train = np.array([])
            self.buzztype_train = np.array([])
            self.wav_train = np.array([])
            self.segment_train = np.array([])
            self.location_train = np.array([])
        elif self.split == 'loc':
            # Dynamically get available locations
            unique_locations = list(set(self.location))
            # if 'unknown' in unique_locations:
            #     unique_locations.remove('unknown')
            unique_locations = sorted(unique_locations)
            
            if self.seed_data not in range(1, len(unique_locations) + 1):
                raise Exception(f'"seed_data" ({self.seed_data}) must be between 1 and {len(unique_locations)} for locations: {unique_locations}')
            
            cv_folds = {}
            for f, test_loc in enumerate(unique_locations):
                train_indices = [i for i, l in enumerate(self.location) if l != test_loc]
                test_indices = [i for i, l in enumerate(self.location) if l == test_loc]
                cv_folds[f] = {'train': train_indices, 'test': test_indices}
            
            selected_fold = self.seed_data - 1
            train_indices_sd = cv_folds[selected_fold]['train']
            test_indices_sd = cv_folds[selected_fold]['test']
            
            print(f'Using location-based split: Test location = {unique_locations[selected_fold]}')
            # Select train data
            self.data_train = self.data[train_indices_sd]
            self.label_train = self.label[train_indices_sd]
            self.buzztype_train = self.buzztype[train_indices_sd]
            self.wav_train = self.wav[train_indices_sd]
            self.segment_train = self.segment[train_indices_sd]
            self.location_train = self.location[train_indices_sd]
            # Select test data
            self.data_test = self.data[test_indices_sd]
            self.label_test = self.label[test_indices_sd]
            self.buzztype_test = self.buzztype[test_indices_sd]
            self.wav_test = self.wav[test_indices_sd]
            self.segment_test = self.segment[test_indices_sd]
            self.location_test = self.location[test_indices_sd]
        elif self.split == 'cv':
            number_of_folds = 5
            if self.seed_data not in np.arange(1, number_of_folds+1, 1):
                raise Exception(f'Parameter "self.seed" ({self.seed_data}) must be in {list(np.arange(1, number_of_folds+1, 1))}')
            
            # Dynamically generate segs
            unique_locations = list(set(self.location))
            unique_labels = list(set(self.label))
            segs = {}
            for loc in unique_locations:
                for label in unique_labels:
                    segs[f'{loc}_{label}'] = []
            
            print(f'Dynamic segs created for locations: {unique_locations}, labels: {unique_labels}')
            for i, (label_i, location_i) in enumerate(zip(self.label, self.location)):
                segs[f'{location_i}_{label_i}'].append(i)
            cv_folds = {}
            for f in range(number_of_folds):
                test_indices = []
                train_indices = []
                for key in segs:
                    # this manoeuver does not let the overlapping segments be in separate sets
                    arr = segs[key]
                    num_test_segs_key = np.round(len(arr)/number_of_folds)
                    fold_starts = [int(num_test_segs_key*k) for k in range(number_of_folds)]
                    fold_starts = fold_starts + [len(arr)]
                    if f == 0:
                        test_indices_key = arr[0:fold_starts[1]]
                        train_indices_key = arr[fold_starts[1]+1:]
                    elif 0<f<number_of_folds-1:
                        test_indices_key = arr[fold_starts[f]:fold_starts[f+1]]
                        train_indices_key = arr[:fold_starts[f]-1] + arr[fold_starts[f+1]+1:]
                    else:
                        test_indices_key = arr[fold_starts[f]:]
                        train_indices_key = arr[:fold_starts[f]-1]
                    test_indices = test_indices + test_indices_key
                    train_indices = train_indices + train_indices_key
                cv_folds[f] = {'train':train_indices, 'test':test_indices}
            train_indices_sd = cv_folds[self.seed_data-1]['train']
            test_indices_sd = cv_folds[self.seed_data-1]['test']
            # Select train data
            self.data_train = self.data[train_indices_sd]
            self.label_train = self.label[train_indices_sd]
            self.buzztype_train = self.buzztype[train_indices_sd]
            self.wav_train = self.wav[train_indices_sd]
            self.segment_train = self.segment[train_indices_sd]
            self.location_train = self.location[train_indices_sd]
            # Select test data
            self.data_test = self.data[test_indices_sd]
            self.label_test = self.label[test_indices_sd]
            self.buzztype_test = self.buzztype[test_indices_sd]
            self.wav_test = self.wav[test_indices_sd]
            self.segment_test = self.segment[test_indices_sd]
            self.location_test = self.location[test_indices_sd]
        else:
            raise Exception('Split must be either leave-one-location-out ("loc") or cross-validation ("cv")')
        
    def __getitem__(self, index):
        if self.mode == 'train':
            spectrogram, target, buzztype, wav, segment, location = self.data_train[index], self.label_train[index], self.buzztype_train[index], self.wav_train[index], self.segment_train[index], self.location_train[index]
            spectrogram = torch.tensor(spectrogram)
            spectrogram = spectrogram[None, :]
            return spectrogram, target, buzztype, wav, segment, location
        elif self.mode == 'test':
            spectrogram, target, buzztype, wav, segment, location = self.data_test[index], self.label_test[index], self.buzztype_test[index], self.wav_test[index], self.segment_test[index], self.location_test[index]
            spectrogram = torch.tensor(spectrogram)
            spectrogram = spectrogram[None, :]
            return spectrogram, target, buzztype, wav, segment, location

    def __len__(self):
        if self.mode == 'test':
            return len(self.data_test)
        elif self.mode == 'train':
            return len(self.data_train)

class dataloader_gnezdilnice():
    def __init__(self, args, datasets, dataset_names=None):
        # Support for multiple datasets
        if isinstance(datasets, list):
            print(f'Merging {len(datasets)} datasets')
            self.dataset_names = dataset_names if dataset_names else [f'dataset_{i+1}' for i in range(len(datasets))]
            self.dataset = self._merge_datasets(datasets)
        else:
            self.dataset = datasets
            self.dataset_names = None
            
        self.method = args.method
        self.split = args.split
        self.faint_bool = args.faint
        self.high_bool = args.high
        self.seed_data = args.seed_data
        self.batch_size = args.batch_size  
        self.seed_fix = args.seed_fix
        
        if self.method in ['flip', 'cuttime', 'cutfreq']:
            self.transform_train = None
        else:
            self.transform_train = None
    
    def _merge_datasets(self, dataset_list):
        """Merge multiple datasets"""
        merged = {
            'data': [],
            'label': [],
            'wav': [],
            'segment': [],
            'buzz_type': [],
            'location': []
        }
        
        for i, dataset in enumerate(dataset_list):
            # Get dataset name in abbreviated form
            dataset_name = gnezdilnice_utils.shorten_dataset_name(self.dataset_names[i]) if self.dataset_names else f'dataset{i+1}'
            print(f'  Processing dataset {i+1}/{len(dataset_list)} ({dataset_name}) with {len(dataset["data"])} samples')
            
            for key in merged.keys():
                if key == 'location':
                    # Use shortened dataset name for location
                    if key in dataset:
                        # Add shortened dataset name to existing location value
                        prefixed_locations = [f'{dataset_name}_{loc}' for loc in dataset[key]]
                        merged[key].extend(prefixed_locations)
                    else:
                        # Only shortened dataset name if location does not exist
                        merged[key].extend([dataset_name] * len(dataset['data']))
                elif key in dataset:
                    merged[key].extend(dataset[key])
                else:
                    # Fill with default value if key does not exist
                    if key == 'buzz_type':
                        merged[key].extend([''] * len(dataset['data']))
        
        print(f'Merged dataset created with {len(merged["data"])} total samples')
        return merged

    def run(self, mode):
        if mode == 'train':
            # print(f'\tSamples per location: {pd.Series(self.dataset["location"]).value_counts().to_dict()}')
            train_dataset = dataset_gnezdilnice(dataset = self.dataset,
                                           split = self.split,
                                           method = self.method,
                                           faint_bool = self.faint_bool,
                                           high_bool = self.high_bool,
                                           mode = 'train',
                                           seed_data = self.seed_data,
                                           transform = self.transform_train
                                              )                       
                                              
            random.seed(self.seed_fix)
            torch.manual_seed(self.seed_fix)
            train_loader = DataLoader(dataset=train_dataset,
                                      batch_size=self.batch_size,
                                      shuffle=True,
                                      drop_last = True)                        
            return train_loader
        elif mode == 'test':
            test_dataset = dataset_gnezdilnice(dataset = self.dataset,
                                          split = self.split,
                                          method = self.method,
                                          faint_bool = self.faint_bool,
                                          high_bool = self.high_bool,
                                          mode = 'test',
                                          seed_data = self.seed_data,
                                          transform = None
                                              )

            test_loader = DataLoader(dataset=test_dataset,
                                     batch_size=128, # Manually set to higher value to make it go faster
                                     shuffle=False,
                                     drop_last = False)                                                         
            return test_loader
