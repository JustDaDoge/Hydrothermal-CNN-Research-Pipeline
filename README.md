# Hydrothermal-CNN-Research-Pipeline

Pipeline which 1. retrieves multispectral and inSAR imagery from Google Earth Engine and ASF_Datasearch, 2. filters samples based on percent valid, location, NDVI, cloudcover, etc, 3. processes multispectral data in a 3 channel sample using sabins ratio, 4. processes inSAR data into a 3 channel sample (unw phase, correlation, phase grad), 5. trains 3 models(inSAR, multispectral, and ensemble) on respective datasets using a custom-built CNN architecture. 

Note: training was conducted in a google colab environment, therefore all training files are designed that way. Please accommodate accordingly. 

### Libraries Used
Install all via pip install [library name]

asf_search==12.2.3
earthengine_api==1.7.35
hyp3_sdk==7.7.7
matplotlib==3.11.1
numpy==2.5.1
pandas==3.0.5
rasterio==1.5.0
Requests==2.34.2
scikit_learn==1.9.0
Shapely==2.1.2
torch==2.12.1+cu126
torchmetrics==1.9.0
torchvision==0.27.1+cu126
tqdm==4.68.3

### Tests

This pipeline is designed to test the reliability of inSAR data at classifying whether a snapshot contains a hydrothermal deposit.

Designed to prevent geological overfitting by balancing the lithologies accross datasets, which was quite challenging.
