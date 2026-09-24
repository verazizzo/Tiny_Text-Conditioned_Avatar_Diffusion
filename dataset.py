import kagglehub

# Download latest version
path = kagglehub.dataset_download("akp2005/googles-cartoon-set")

print("Path to dataset files:", path)