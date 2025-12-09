    
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2
import random
import os

import seaborn as sns
from pathlib import Path
import tensorflow
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

from PIL import Image
import itertools

#use pytorch so we can run on GPU
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, datasets
import torch.optim as optim
import random
from torchmetrics import MeanSquaredError

#lighting is a high-level interface for PyTorch that helps automate many aspects of PyTorch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

#our CNN models to work with
from torchvision import models

import sqlite3
import datetime

traindf_save_path = "dataset/train_df.pkl"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

#--------------------------------------------------------

def set_requires_grad(model, requires_grad):
    for param in model.parameters():
        param.requires_grad = requires_grad

database_name = 'model_training_database.db'

def setup_database(db_name='model_training_database.db'):
    with sqlite3.connect(database_name, timeout=10) as conn:
        cursor = conn.cursor()
    
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS experiments (
            run_id INTEGER PRIMARY KEY,
            model_name TEXT NOT NULL,
            final_cnn_feat_ct INTEGER,
            final_mlp_feat_ct INTEGER,
            mlp_blocks INTEGER,
            mlp_nodes INTEGER,
            overall_dropout REAL,
            learning_rate REAL,
            modality_dropout REAL,          
            final_val_rmse REAL,
            final_val_rmse_img_only REAL,  
            best_epoch INTEGER,
            timestamp TEXT
        );
        """
        cursor.execute(create_table_sql)
        conn.commit()

def save_results_to_database(run_id, final_rmse, final_rmse_img_only, best_epoch, db_name=database_name):
    with sqlite3.connect(database_name, timeout=10) as conn:
        cursor = conn.cursor()
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        update_sql = """
            UPDATE experiments
            SET 
                final_val_rmse = ?,
                final_val_rmse_img_only = ?,  
                best_epoch = ?,
                timestamp = ?
            WHERE run_id = ?
            """
        cursor.execute(update_sql, (final_rmse, final_rmse_img_only, best_epoch, timestamp, run_id))
        conn.commit()
    print(f"Results for run_id {run_id} saved in database")

def get_best_run_from_db(params_filter, db_name='model_training_database.db'):
    #get the run corresponding to the lowest RMSE
    with sqlite3.connect(database_name, timeout=10) as conn:
        cursor = conn.cursor()
        
        where = ["final_val_rmse IS NOT NULL"] #only look at finished runs
        filter_values = []
        
        # Example: If mlp_blocks is fixed, we use that to say "currently in step 1" (finding CNN)
        for key, value in params_filter.items():
            if value is not None:
                where.append(f"{key} = ?")
                filter_values.append(value)
                
        where_clause = " AND ".join(where)

        # find lowest RMSE
        sql_query = f"""
            SELECT * FROM experiments
            WHERE {where_clause}
            ORDER BY final_val_rmse ASC
            LIMIT 1;
        """
        cursor.execute(sql_query, filter_values)
        
        # get result and column names
        best_run_data = cursor.fetchone()
        if best_run_data is None:
            return None

        columns = [desc[0] for desc in cursor.description]
    
    if best_run_data:
        # convert tuple result back into dictionary
        return dict(zip(columns, best_run_data))
    return None

class MultimodalDataset(Dataset):
    #Tabular and Image dataset

    def __init__(self, pickle_file):
        self.pickle_file = pickle_file
        self.tabular = pd.read_pickle(pickle_file)
        self.targets = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'GDM_g', 'Dry_Total_g']
        self.features = [c for c in self.tabular.columns if c not in self.targets]

        #potential source for future debugging - BOOKMARK
        self.transform = transforms.Compose([transforms.Resize((224, 224)),transforms.ToTensor(),transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])

    def __len__(self):
        return len(self.tabular)

    def __getitem__(self, idx):
        row = self.tabular.iloc[idx]
        #image tensor
        img_path = "dataset/" + row.name
        img = Image.open(img_path).convert('RGB')
        img_tensor = self.transform(img)
        #tabular tensor
        tabular_tensor = torch.FloatTensor(row[self.features].values)
        #target tensor
        target_tensor = torch.FloatTensor(row[self.targets].values)

        return img_tensor, tabular_tensor, target_tensor
    
class MultiModalModel(nn.Module):
    def __init__(self, cnn_model, cnn_output_dim, final_cnn_feat_ct=512, final_mlp_feat_ct=64, mlp_blocks=2, mlp_nodes=128, overall_dropout=0.2, freeze_mlp=False):
        
        super().__init__()
        
        self.cnn_model = cnn_model
        self.final_cnn_feat_ct = final_cnn_feat_ct
        #the final count of features
        self.feature_fusion_size = final_cnn_feat_ct + final_mlp_feat_ct
        tab_head_dims = 6
        
        #head 1 of 2: MLP
        layers = []
        current_in_dim = tab_head_dims
        for i in range(mlp_blocks): #expandable MLP definition
            out_dim = mlp_nodes
            layers.append(nn.Linear(current_in_dim, out_dim))
            layers.append(nn.BatchNorm1d(out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(overall_dropout))
            current_in_dim = out_dim
        
        layers.append(nn.Linear(current_in_dim, final_mlp_feat_ct))
        self.tabular_head = nn.Sequential(*layers)
        
        set_requires_grad(self.tabular_head, not freeze_mlp)
        print(f"MLP head training: {not freeze_mlp}")

        #head 2 of 2: CNN
        self.image_head = nn.Sequential(
            #flatten the feature maps to (1,1,2048)
            nn.AdaptiveAvgPool2d((1, 1)),
            #flatten the tensor to (Batch, 2048)
            nn.Flatten(), 
            nn.Dropout(p=overall_dropout), 

            #reduce feature size before fusion
            nn.Linear(cnn_output_dim, final_cnn_feat_ct) 
        )

        #final processing module
        self.final_regression_head = nn.Sequential(
            nn.Linear(self.feature_fusion_size, 256),
            nn.ReLU(),
            nn.Dropout(overall_dropout),
            #reduce to 5 features; the 5 biomass components
            nn.Linear(256, 5)
        )
        
    #for training
    def forward(self, img_tensor, tab_tensor):

        #Image Processing
        img_ft_preprocc = self.cnn_model(img_tensor) # Extracts features
        img_features = self.image_head(img_ft_preprocc) # Pools, Flattens, and Maps to #final_size features

        #Tabular Feature Processing
        tab_features = self.tabular_head(tab_tensor)

        #Concatenate the feature vectors
        combined_features = torch.cat((img_features, tab_features), dim=1)

        #Final Regression Head: takes the combined features and maps them to 5 target values
        prediction = self.final_regression_head(combined_features)

        return prediction
    
class MultiModalTrainer(pl.LightningModule):
    
    def __init__(self, multimodal_model, learning_rate, modality_dropout_rate, run_id, full_params):
        super().__init__()
        self.save_hyperparameters(ignore=['multimodal_model']) 
        
        self.model = multimodal_model
        self.learning_rate = learning_rate
        self.modality_dropout_rate = modality_dropout_rate

        self.run_id = run_id
        self.full_params = full_params
        self.best_val_rmse = torch.tensor(float('inf'))
        self.best_val_rmse_img_only = torch.tensor(float('inf'))  # ← ADD THIS
        self.best_epoch = 0
        
        self.loss_fn = nn.MSELoss(reduction='none')
        self.val_rmse_metrics = nn.ModuleList([
            MeanSquaredError(squared=False) for _ in range(5)
        ])
        self.target_names = ['rmse_clover', 'rmse_dead', 'rmse_green', 'rmse_gdm', 'rmse_total']

    #Forward Pass
    def forward(self, img, tab):
        return self.model(img, tab)

    #Training Steps
    def training_step(self, batch, batch_idx):
        img, tab, target = batch
        
        #modality dropout - essential for allocating image-only capabilities
        if random.random() < self.modality_dropout_rate:
            #replaces the tabular_tensor with zeros to force the model to rely on the image only
            tab = torch.zeros_like(tab, device=tab.device) 
        
        #Prediction and Loss
        predictions = self(img, tab) #executes __call__ which automatically redirects to forward

        #calculate and log loss
        loss_tensor = self.loss_fn(predictions, target)
        loss = torch.mean(loss_tensor)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        return loss

    #Validation
    def validation_step(self, batch, batch_idx):
        img, tab, target = batch
        
        # Standard multimodal prediction
        predictions = self(img, tab)
        
        # Image-only prediction (simulates test conditions)
        predictions_img_only = self(img, torch.zeros_like(tab, device=tab.device))
        
        # Calculate RMSE for each target - MULTIMODAL
        for i in range(5):
            self.val_rmse_metrics[i].update(predictions[:, i], target[:, i])
        
        # Calculate and log loss for multimodal
        loss_tensor = self.loss_fn(predictions, target)
        mean_loss = torch.mean(loss_tensor)
        self.log('val_loss', mean_loss, on_step=False, on_epoch=True, logger=True)
        
        # Calculate and log IMAGE-ONLY metrics (critical for test performance)
        loss_tensor_img_only = self.loss_fn(predictions_img_only, target)
        mean_loss_img_only = torch.mean(loss_tensor_img_only)
        self.log('val_loss_img_only', mean_loss_img_only, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        
        # Store image-only predictions for epoch-end RMSE calculation
        if not hasattr(self, 'img_only_preds'):
            self.img_only_preds = []
            self.img_only_targets = []
        
        self.img_only_preds.append(predictions_img_only.detach())
        self.img_only_targets.append(target.detach())
        
        if not hasattr(self, 'val_preds'):
            self.val_preds = []
            self.val_targets = []

        self.val_preds.append(predictions.detach().cpu())
        self.val_targets.append(target.detach().cpu())

        return mean_loss
    
    #Reporting final metrics
    def on_validation_epoch_end(self):
        # 1. Safe retrieval of val_loss
        val_loss = self.trainer.callback_metrics.get("val_loss", torch.tensor(float('nan')))
        self.log('val_loss_epoch', val_loss, prog_bar=False, logger=True)

        # 2. Calculate multimodal RMSE (Standard Metrics)
        avg_rmse_sum = 0.0
        for i, metric in enumerate(self.val_rmse_metrics):
            epoch_rmse = metric.compute()
            # Ensure target names align with metrics
            name = self.target_names[i] if i < len(self.target_names) else f"target_{i}"
            
            self.log(f'val_{name}', epoch_rmse, prog_bar=True, logger=True)
            avg_rmse_sum += epoch_rmse
            metric.reset()

        # Avoid division by zero
        num_metrics = len(self.val_rmse_metrics)
        avg_rmse_epoch = avg_rmse_sum / num_metrics if num_metrics > 0 else torch.tensor(0.0)
        self.log('val_avg_rmse', avg_rmse_epoch, prog_bar=True, logger=True)

        # 3. Calculate IMAGE-ONLY RMSE
        # Check if we have predictions and targets
        if hasattr(self, 'img_only_preds') and len(self.img_only_preds) > 0:
            
            # Concatenate lists into tensors
            all_preds = torch.cat(self.img_only_preds, dim=0)
            all_targets = torch.cat(self.img_only_targets, dim=0)
            
            if self.trainer.num_devices > 1:
                all_preds = self.all_gather(all_preds)
                all_targets = self.all_gather(all_targets)

                if all_preds.dim() == 3:
                    all_preds = all_preds.flatten(0, 1)
                    all_targets = all_targets.flatten(0, 1)


            img_only_rmse_sum = 0.0
            num_targets = all_preds.shape[1] # Dynamic detection of targets
            
            for i in range(num_targets):
                # Calculate MSE then Sqrt to get RMSE
                mse = torch.mean((all_preds[:, i] - all_targets[:, i]) ** 2)
                img_only_rmse = torch.sqrt(mse)
                
                # Dynamic naming
                name = self.target_names[i] if i < len(self.target_names) else f"target_{i}"
                log_name = f'val_{name}_img_only'
                
                # Log metric. sync_dist=True ensures correct logging in DDP
                self.log(log_name, img_only_rmse, prog_bar=False, logger=True, sync_dist=True)
                img_only_rmse_sum += img_only_rmse
            
            avg_img_only_rmse = img_only_rmse_sum / num_targets
            self.log('val_avg_rmse_img_only', avg_img_only_rmse, prog_bar=True, logger=True, sync_dist=True)
            
            # 4. Best Model Logic
            # Update best score logic based on image-only performance
            if avg_img_only_rmse < self.best_val_rmse_img_only:
                self.best_val_rmse_img_only = avg_img_only_rmse
                self.best_epoch = self.trainer.current_epoch
                self.best_val_rmse = avg_img_only_rmse

                self.log('best_val_rmse_img_only', self.best_val_rmse_img_only, prog_bar=True, logger=True)

            # 5. Cleanup to prevent OOM
            # Explicitly clear the lists
            self.img_only_preds.clear()
            self.img_only_targets.clear()

        else:
            # Fallback to multimodal RMSE if image-only not available
            if avg_rmse_epoch < self.best_val_rmse:
                self.best_val_rmse = avg_rmse_epoch
                self.best_epoch = self.trainer.current_epoch

        if hasattr(self, 'val_preds'):
            all_preds = torch.cat(self.val_preds, dim=0).numpy()
            all_targets = torch.cat(self.val_targets, dim=0).numpy()

            np_save_dir = os.path.join(self.trainer.default_root_dir or ".", "npy_outputs")
            os.makedirs(np_save_dir, exist_ok=True)

            np.save(os.path.join(np_save_dir, f"val_preds_epoch_{self.current_epoch}.npy"), all_preds)
            np.save(os.path.join(np_save_dir, f"val_targets_epoch_{self.current_epoch}.npy"), all_targets)

            self.val_preds.clear()
            self.val_targets.clear()

    #perform the final database update
    def on_train_end(self):
        if self.trainer.is_global_zero:
            print(f"Logging the results for run ID {self.run_id}...")
            save_results_to_database(
                run_id=self.run_id,
                final_rmse=self.best_val_rmse.item(),
                final_rmse_img_only=self.best_val_rmse_img_only.item(),
                best_epoch=self.best_epoch,
                db_name=database_name
            )

    def configure_optimizers(self): #name essential to pytorchlighting
        #all parameters that require gradients
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        #check if list is empty
        if not trainable_params:
        # EVERYTHING is accidentally frozen.
            raise RuntimeError("Optimizer initialized with an empty parameter list. Check model freezing logic.")
        
        optimizer = torch.optim.Adam(trainable_params, lr=self.learning_rate)
        return optimizer
    
def load_cnn_model(model_name, freeze=False):
        """Loads the CNN backbone and optionally freezes its parameters."""
        if 'resnet' in model_name:
            if model_name == 'resnet18':
                model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                output_dim = 512
            elif model_name == 'resnet50':
                model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
                output_dim = 2048
            backbone = nn.Sequential(*list(model.children())[:-1]) 
        elif 'efficientnet' in model_name:
            if model_name == 'efficientnet_b1':
                model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
                output_dim = 1280 
                backbone = model.features 
        elif model_name == 'regnet_y_8gf':
            model = models.regnet_y_8gf(weights=models.RegNet_Y_8GF_Weights.DEFAULT)
            output_dim = 1512
            backbone = nn.Sequential(model.stem,model.trunk_output)
        else:
            raise ValueError(f"Model {model_name} not supported.")
            
        if freeze:
            set_requires_grad(backbone, False)
            print(f"CNN backbone ({model_name}) parameters are frozen.")

        return backbone, output_dim

def run_training(params, train_loader, val_loader, cnn_model, cnn_out_dim, freeze_mlp):

    # connect to the database and initiate a run ID -----------------------------------------------------------
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(database_name, timeout=10) as conn:

        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO experiments (
                timestamp, model_name, final_cnn_feat_ct, final_mlp_feat_ct, 
                mlp_blocks, mlp_nodes, overall_dropout, learning_rate, modality_dropout
            ) 
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp, params['model_name'], params['final_cnn_feat_ct'], 
                params['final_mlp_feat_ct'], params['mlp_blocks'], 
                params['mlp_nodes'], params['overall_dropout'], 
                params['learning_rate'], params['modality_dropout_rate']
            )
        )
        conn.commit()
        run_id = cursor.lastrowid #get run id generated in SQL 
    print(f"New training procedure reserved with run_id: {run_id}")

    LOCAL_CHECKPOINT_DIR = "checkpoints"
    LOCAL_LOG_DIR = "lightning_logs"

    #set the model up for passing into the trainer given specific parameters ------------------------------------------
    model = MultiModalModel(
        cnn_model=cnn_model,
        cnn_output_dim=cnn_out_dim,
        final_cnn_feat_ct=params['final_cnn_feat_ct'],
        final_mlp_feat_ct=params['final_mlp_feat_ct'],
        mlp_blocks=params['mlp_blocks'],
        mlp_nodes=params['mlp_nodes'],
        overall_dropout=params['overall_dropout'],
        freeze_mlp=freeze_mlp
    )

    # Instantiate the trainer --------------------------------
    trainer_module = MultiModalTrainer(
        model, 
        learning_rate=params['learning_rate'], 
        modality_dropout_rate=params['modality_dropout_rate'],
        run_id=run_id,               
        full_params=params          
    )

    # set up callback and the trainer (pytorch lightning) ----------------------------------------------------------------------------
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss_img_only",  # ← CHANGE THIS
        mode="min", 
        save_top_k=1, 
        dirpath=LOCAL_CHECKPOINT_DIR,
        filename=f"epoch={{epoch}}-val_img_only={{val_loss_img_only:.4f}}-runid={run_id}"
    )

    trainer = pl.Trainer(
        max_epochs=30,
        callbacks=[checkpoint_callback, EarlyStopping(monitor="val_loss_img_only", patience=4, mode="min")],
        logger=TensorBoardLogger(save_dir=LOCAL_LOG_DIR, name="hierarchical_tuning"),
        accelerator="gpu",
        devices=1,
        precision=16,
        log_every_n_steps=5
    )

    #-------------------------------------------------------- RUN -------------------------------------------------------
    print(f"Starting Run ID {run_id}")
    
    try:
        trainer.fit(trainer_module, train_loader, val_loader) 
    except Exception as e:
        print(f"Error during training for run_id {run_id}: {e}")
        return {'run_id': run_id, 'val_rmse': float('inf')}
    finally:
        # ALWAYS clean up, even on success
        del trainer_module
        del model
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
        
def step_1(train_loader, val_loader, current_best_params):
    
    for cnn_model_name in cnn_options:
        
        cnn_backbone, cnn_out_dim = load_cnn_model(cnn_model_name, freeze=False)
        params = current_best_params.copy()
        params['model_name'] = cnn_model_name
        
        print(f"CNN Testing: {cnn_model_name}")
        #runs and saves to database
        run_training(params, train_loader, val_loader, cnn_backbone, cnn_out_dim, freeze_mlp=True) #MLP must be frozen at this step

    fixed_filters = {
        #the blocks and nodes will have not varied, telling the helper function that we are looking for a CNN and are in step 1
        'mlp_blocks': current_best_params['mlp_blocks'], 
        'mlp_nodes': current_best_params['mlp_nodes'],
    }
    best_run = get_best_run_from_db(fixed_filters)

    if best_run:
        current_best_params['model_name'] = best_run['model_name']
        print(f"\nBest CNN model selected: {best_run['model_name']} (RMSE: {best_run['final_val_rmse']:.4f})")
    return current_best_params

def step_2(train_loader, val_loader, current_best_params):

    cnn_backbone, cnn_out_dim = load_cnn_model(current_best_params['model_name'], freeze=True)
    
    for mlp_blocks, mlp_nodes in itertools.product(mlp_block_cts, mlp_node_cts):
        
        params = current_best_params.copy()
        params['mlp_blocks'] = mlp_blocks
        params['mlp_nodes'] = mlp_nodes
        
        print(f"MLP Testing: {mlp_blocks} Blocks, {mlp_nodes} Nodes")
        run_training(params, train_loader, val_loader, cnn_backbone, cnn_out_dim, freeze_mlp=False)

    #a filter to tell the helper function that we are on step 2
    fixed_filters = {
        'model_name': current_best_params['model_name'],
    }
    best_run = get_best_run_from_db(fixed_filters) 

    if best_run:
        current_best_params['mlp_blocks'] = best_run['mlp_blocks']
        current_best_params['mlp_nodes'] = best_run['mlp_nodes']
        print(f"\nBest MLP Architecture: {best_run['mlp_blocks']} Blocks, {best_run['mlp_nodes']} Nodes (RMSE: {best_run['final_val_rmse']:.4f})")
    return current_best_params

def step_3(train_loader, val_loader, current_best_params):
    
    cnn_backbone, cnn_out_dim = load_cnn_model(current_best_params['model_name'], freeze=False)
    final_grid = list(itertools.product(final_cnn_feat_cts, final_mlp_feat_cts, overall_dropouts, learning_rates, modality_dropout_rates))

    print(f"\n Performing grid search over additional hyperparameters using best CNN and MLP selected ({len(final_grid)} combinations)")
    for i, (final_cnn, final_mlp, dropout, lr, mod_dropout) in enumerate(final_grid):
        print(f"\n Search {i+1}/{len(final_grid)} ")
        
        params = current_best_params.copy()
        params['final_cnn_feat_ct'] = final_cnn
        params['final_mlp_feat_ct'] = final_mlp
        params['overall_dropout'] = dropout
        params['learning_rate'] = lr
        params['modality_dropout_rate'] = mod_dropout
        
        run_training(params, train_loader, val_loader, cnn_backbone, cnn_out_dim, freeze_mlp=False)

    final_best_run = get_best_run_from_db({})
    print(f"\nBest Model: {final_best_run['model_name']}, Best MLP Blocks: {final_best_run['mlp_blocks']}, Best Nodes: {final_best_run['mlp_nodes']}")
    print(f"Final Validation RMSE: {final_best_run['final_val_rmse']:.4f}")
    return params

if __name__ == "__main__": 

    df_train = pd.read_csv('dataset/train.csv')

    #create metadata df of the given information
    metadata_cols = ['image_path', 'Sampling_Date', 'State', 'Species', 'Pre_GSHH_NDVI', 'Height_Ave_cm']
    metadata_df = df_train[metadata_cols].drop_duplicates(subset='image_path').set_index('image_path')
    #create pivot for of each image (yields one row for each image)
    pivot_df = df_train.pivot_table(index='image_path',columns='target_name',values='target')
    #combine the two (the df that will be reduced throughout the EDA)
    combined_df = pivot_df.merge(metadata_df, left_index=True, right_index=True)

    targets = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'GDM_g', 'Dry_Total_g']

    df_final = combined_df.copy()
    df_final['Sampling_Date'] = pd.to_datetime(combined_df['Sampling_Date'])
    df_final['Day_Number'] = (df_final['Sampling_Date'] - df_final['Sampling_Date'].min()).dt.days

    numeric_features = ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'Day_Number']
    categorical_features = ['State', 'Species']

    #to include the categorical features we need to encode them
    cat_encoded = pd.get_dummies(df_final[categorical_features], drop_first=False).astype(int)
    df_final = pd.concat([df_final, cat_encoded], axis=1)

    #remove categorical columns after cat_encoding
    df_final = df_final.drop(columns=['Sampling_Date'])
    df_final = df_final.drop(columns=['State']) #we have each unique value be it's own column because each one influences the target values in it's own way
    df_final = df_final.drop(columns=['Species']) #we have each unique value be it's own column because each one influences the target values in it's own way

    features = pd.concat([df_final[numeric_features], cat_encoded], axis=1)
    correlations2 = pd.DataFrame(index=features.columns, columns=targets, dtype=float)
    # %%
    numeric_features_final = ['Pre_GSHH_NDVI', 'Height_Ave_cm'] 
    categorical_features_final = ['State'] 

    state_cols = [col for col in cat_encoded.columns if col.startswith('State_')]

    features_final = pd.concat([
        df_final[numeric_features_final], 
        df_final[state_cols]
    ], axis=1)

    tab_head_dims = features_final.shape[1]

    print(f"\n--- Post-Analysis Feature Set ---")
    print(f"Final structured features (tab_head_dims): {tab_head_dims}")
    print("Features kept for the MultiModal Model:")
    print(features_final.columns.tolist())

    df_final_filtered = pd.concat([
        df_final[targets],
        features_final
    ], axis=1)

    tab_head_dims = features_final.shape[1]

    numeric_cols_to_normalize = numeric_features_final.copy()
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    df_final_filtered[numeric_cols_to_normalize] = scaler.fit_transform(
        df_final_filtered[numeric_cols_to_normalize]
    )

    traindf_save_path = "dataset/train_df.pkl"
    df_final_filtered.to_pickle(traindf_save_path)
    print(f"Saved {traindf_save_path} for future access")

    #report model training progress to local or remote file systems in TensorBoard format ------------------------------------------
    logger = TensorBoardLogger(save_dir="lightning_logs", name="cifar10_cnn")

    #stop training if the validation loss hasn’t been improving for 5 epochs ---------------------------------
    early_stopping = EarlyStopping(monitor="val_loss", patience=5, mode="min", verbose=False)

    #a helper method to allow us to quickly access different pre-trained CNN models
    

    # %%
    #the parameters to tune
    cnn_options = ['resnet18', 'resnet50', 'efficientnet_b1', 'regnet_y_8gf']
    final_cnn_feat_cts = [192, 256]
    final_mlp_feat_cts = [48, 96]
    mlp_block_cts = [1, 2, 3]
    mlp_node_cts = [48, 96, 128]
    overall_dropouts = [0.1, 0.2]
    learning_rates = [1e-4, 5e-4]
    modality_dropout_rates = [0.25, 0.35]

    initial_params = {
        'model_name': None,
        'final_cnn_feat_ct': 512,
        'final_mlp_feat_ct': 64,
        'mlp_blocks': 2,
        'mlp_nodes': 128,
        'overall_dropout': 0.2,
        'learning_rate': 1e-4,
        'modality_dropout_rate': 0.2
    }

    setup_database()

    #load cnn models prior to avoid download issues
    for model_name in cnn_options:
        print(f"Downloading/Verifying: {model_name}...")
        load_cnn_model(model_name, freeze=True)

    #split the data into test/train (20/80)
    all_training_data = MultimodalDataset(traindf_save_path)
    train_size = int(0.8 * len(all_training_data))
    val_size = len(all_training_data) - train_size

    train_dataset, val_dataset = random_split(all_training_data, [train_size, val_size], generator=torch.Generator().manual_seed(38))
    #num_workers must be 0 in a jupyter notebook because there are issues with fork()
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True) 
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4, persistent_workers=True, pin_memory=True)

    #initialize starting search values
    best_params = initial_params.copy()
    print("")
    #---------------------------------------------------------------------------------------------------
    # Tune CNN Model
    best_params = step_1(train_loader, val_loader, best_params)
    # Tune MLP Architecture
    best_params = step_2(train_loader, val_loader, best_params)
    # Tune Final Hyperparameters
    best_params = step_3(train_loader, val_loader, best_params)
    #-----------------------------------------------------------------------------------------------------

    print("\n!-- All Training Finished --!")
    print(f"Final Architecture: CNN={best_params['model_name']}, MLP Blocks={best_params['mlp_blocks']}, MLP Nodes={best_params['mlp_nodes']}")


