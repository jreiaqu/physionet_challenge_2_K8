#!/usr/bin/env python

# Edit this script to add your team's code. Some functions are *required*, but you can edit most parts of the required functions,
# change or remove non-required functions, and add your own functions.

################################################################################
#
# Optional libraries, functions, and variables. You can change or remove them.
#
################################################################################

import numpy as np
import os
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from helper_code import *

################################################################################
# Path & Constant Configuration (Added for Robustness)
################################################################################

# Get the absolute directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Build the absolute path to the CSV file relative to the script location
DEFAULT_CSV_PATH = os.path.join(SCRIPT_DIR, 'channel_table.csv')

N_CHANNELS = 9

################################################################################
#
# Required functions. Edit these functions to add your code, but do not change the arguments for the functions.
#
################################################################################

# Train your models. This function is *required*. You should edit this function to add your code, but do *not* change the arguments
# of this function. If you do not train one of the models, then you can return None for the model.

# Train your model.
def train_model(data_folder, model_folder, verbose, csv_path=DEFAULT_CSV_PATH):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Find the data files.
    if verbose:
        print('Finding the Challenge data...')

    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patient_metadata_list = find_patients(patient_data_file)
    num_records = len(patient_metadata_list)

    if num_records == 0:
        raise FileNotFoundError('No data were provided.')

    model = SimpleCNN1D(n_channels=N_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    # Iterate over the records to extract the features and labels.
    batch_size = 32 
    num_epochs = 30 
    
    # Train the models on the features.
    if verbose:
        print('Training the model on the data...')

    for epoch in range(num_epochs):
            
        batch_features = []
        batch_labels = []
        pbar = tqdm(range(num_records), desc="Extracting Features", unit="record", disable=not verbose)

        for i in pbar:
            try:
                # Extract identifiers for this specific record
                record = patient_metadata_list[i]
                patient_id = record[HEADERS['bids_folder']]
                site_id    = record[HEADERS['site_id']]
                session_id = record[HEADERS['session_id']]

                if verbose:
                    pbar.set_postfix({"patient": patient_id})

                # Load the algorithmic annotations.
                algorithmic_annotations_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, site_id, f"{patient_id}_ses-{session_id}_caisr_annotations.edf")
                if not os.path.exists(algorithmic_annotations_file):
                    if verbose: tqdm.write(f"Missing file: {patient_id}. Skipping...")
                    continue

                algorithmic_annotations, algorithmic_fs = load_signal_data(algorithmic_annotations_file)
                
                channel_order = [
                    'caisr_prob_no-ar', 'caisr_prob_arous', 'limb_caisr', 
                    'resp_caisr', 'caisr_prob_n3', 'caisr_prob_n2', 
                    'caisr_prob_n1', 'caisr_prob_r', 'caisr_prob_w'
                ]
                if not all(ch in algorithmic_annotations for ch in channel_order):
                    if verbose: tqdm.write(f"Incomplete channels in {patient_id}. Skipping...")
                    continue

                algorithmic_annotations['limb_caisr'] = algorithmic_annotations['limb_caisr'] / 2.0
                
                resp_signal = algorithmic_annotations['resp_caisr']
                resp_mapped = np.zeros_like(resp_signal, dtype=float)
                resp_mapped[(resp_signal == 4) | (resp_signal == 5)] = 0.5
                resp_mapped[(resp_signal == 1) | (resp_signal == 2) | (resp_signal == 3)] = 1.0
                algorithmic_annotations['resp_caisr'] = resp_mapped

                algorithmic_annotations, algorithmic_fs = match_sampling_rate(algorithmic_annotations, algorithmic_fs)

                signal_matrix = np.array([algorithmic_annotations[ch] for ch in channel_order])

                # Load the diagnoses; these data will not be available in the hidden validation and test sets.
                diagnosis_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
                label = load_diagnoses(diagnosis_file, patient_id)

                batch_features.append(torch.tensor(signal_matrix, dtype=torch.float32))
                batch_labels.append(torch.tensor([float(label)], dtype=torch.float32))

                del signal_matrix 
                del algorithmic_annotations

                if len(batch_features) == batch_size or i == num_records - 1:
                    max_len = max([tensor.shape[1] for tensor in batch_features])

                    padded_features = []
                    for tensor in batch_features:
                        pad_amount = max_len - tensor.shape[1]
                        padded_tensor = F.pad(tensor, (0, pad_amount), mode="constant", value=0.0)
                        padded_features.append(padded_tensor)

                    tensor_batch = torch.stack(padded_features).to(device) 
                    tensor_labels = torch.stack(batch_labels).to(device)

                    optimizer.zero_grad()
                    predictions = model(tensor_batch)
                    loss = criterion(predictions, tensor_labels)
                    loss.backward()
                    optimizer.step()
                                    
                    pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
                    
                    del tensor_batch
                    batch_features.clear()
                    batch_labels.clear()
                    padded_features.clear()

            except Exception as e:
                # If an error occurs (e.g., a record is corrupted), log it and move to the next
                tqdm.write(f"  !!! Error processing record {i+1} ({patient_id}): {e}")
                continue

        pbar.close()

    # Create a folder for the model if it does not already exist.
    os.makedirs(model_folder, exist_ok=True)

    # Save the model.
    save_model(model_folder, model)

    if verbose:
        print('Done.')
        print()

# Load your trained models. This function is *required*. You should edit this function to add your code, but do *not* change the
# arguments of this function. If you do not train one of the models, then you can return None for the model.
def load_model(model_folder, verbose):
    model_filename = os.path.join(model_folder, 'model.pth') 
    model = SimpleCNN1D(n_channels=N_CHANNELS)

    state_dict = torch.load(model_filename, map_location=torch.device('cpu'), weights_only=True)
    
    model.load_state_dict(state_dict)
    model.eval() 
    return model

# Run your trained model. This function is *required*. You should edit this function to add your code, but do *not* change the
# arguments of this function.
def run_model(model, record, data_folder, verbose):
    try:    
        # Extract identifiers from the record dictionary
        patient_id = record[HEADERS['bids_folder']]
        site_id    = record[HEADERS['site_id']]
        session_id = record[HEADERS['session_id']]

        channel_order = [
                'caisr_prob_no-ar', 'caisr_prob_arous', 'limb_caisr', 
                'resp_caisr', 'caisr_prob_n3', 'caisr_prob_n2', 
                'caisr_prob_n1', 'caisr_prob_r', 'caisr_prob_w'
        ]

        # Load Algorithmic Annotations
        algo_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, site_id, f"{patient_id}_ses-{session_id}_caisr_annotations.edf")
        if os.path.exists(algo_file):
            algo_data, algo_data_fs = load_signal_data(algo_file)

            ref_ch = list(algo_data.keys())[0] if len(algo_data) > 0 else None
            
            if ref_ch:
                ref_signal = algo_data[ref_ch]
                ref_fs = algo_data_fs[ref_ch]
                
                if 'limb_caisr' in algo_data:
                    algo_data['limb_caisr'] = algo_data['limb_caisr'] / 2.0
                else:
                    if verbose: print(f"Warning: 'limb_caisr' not found in {patient_id}.")
                    algo_data['limb_caisr'] = np.zeros_like(ref_signal, dtype=float)
                    algo_data_fs['limb_caisr'] = ref_fs
                
                if 'resp_caisr' in algo_data:
                    resp_signal = np.array(algo_data['resp_caisr'])
                    resp_mapped = np.zeros_like(resp_signal, dtype=float)
                    resp_mapped[(resp_signal == 4) | (resp_signal == 5)] = 0.5
                    resp_mapped[(resp_signal == 1) | (resp_signal == 2) | (resp_signal == 3)] = 1.0
                    algo_data['resp_caisr'] = resp_mapped
                else:
                    if verbose: print(f"Warning: 'resp_caisr' not found in {patient_id}.")
                    algo_data['resp_caisr'] = np.zeros_like(ref_signal, dtype=float)
                    algo_data_fs['resp_caisr'] = ref_fs
                    
                for ch in channel_order:
                    if ch not in algo_data:
                        if verbose: print(f"Warning: '{ch}' not found in {patient_id}.")
                        algo_data[ch] = np.zeros_like(ref_signal, dtype=float)
                        algo_data_fs[ch] = ref_fs

                algorithmic_annotations, _ = match_sampling_rate(algo_data, algo_data_fs)
                
                signal_matrix = np.array([algorithmic_annotations[ch] for ch in channel_order])
                signal_matrix_tensor = torch.tensor(signal_matrix, dtype=torch.float32)
                
            else:
                return False, 0.5
        else:
            if verbose: print(f"Warning: Missing file for {patient_id}.")
            return False, 0.5
        
        model.eval()
        input_tensor = signal_matrix_tensor.unsqueeze(0)

        with torch.no_grad():
            logits = model(input_tensor)
            probability_output = torch.sigmoid(logits).item()

        binary_output = bool(probability_output >= 0.5) 

    except Exception as e:
        if verbose: print(f"Unexpected inference error for {record.get('bids_folder', 'Unknown')}: {e}")
        binary_output = False
        probability_output = 0.5

    return binary_output, probability_output

################################################################################
#
# Optional functions. You can change or remove these functions and/or add new functions.
#
################################################################################

class SimpleCNN1D(nn.Module):
    def __init__(self, n_channels=9):
        super(SimpleCNN1D, self).__init__()

        self.conv_blocks = nn.Sequential(
            nn.Conv1d(in_channels=n_channels, out_channels=16, kernel_size=32, stride=1, padding=0),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3),
            
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=32, stride=1, padding=0),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3)
        )
        
        self.adaptive_pool_layer = nn.AdaptiveAvgPool1d(250)
        
        flatten_size = 32 * 250  
        
        self.fc1 = nn.Linear(in_features=flatten_size, out_features=256)
        self.relu_fc = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(p=0.3)
        self.fc2 = nn.Linear(in_features=256, out_features=1)
      
    def forward(self, x):
        x = self.conv_blocks(x)
        
        x = self.adaptive_pool_layer(x)
        
        x = x.view(x.size(0), -1) 
        
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

def match_sampling_rate(algorithmic_annotations, algorithmic_fs):
    max_fs = max(algorithmic_fs.values())
    
    for label, fs in algorithmic_fs.items():
        if fs < max_fs:
            repeats = int(np.round(max_fs / fs))
            algorithmic_annotations[label] = np.repeat(algorithmic_annotations[label], repeats)
            algorithmic_fs[label] = max_fs

    return algorithmic_annotations, algorithmic_fs

# Save your trained model.
def save_model(model_folder, model):
    os.makedirs(model_folder, exist_ok=True)
    
    filename = os.path.join(model_folder, 'model.pth')
    
    torch.save(model.state_dict(), filename)