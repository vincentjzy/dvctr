clear
clc

imageSize = [128, 128, 32];
NUMSPECKLE = 6000; % numSpeckle = 6000 for d1 = d2 = d3 = 1; numSpeckle = 1000 for d1 = d2 = 1, d3 = 0.03;

padding = 8;
batch_size_total = 3200;
batch_size_1 = 1600;
batch_size_2 = batch_size_total - batch_size_1;

datasetFolder = 'train'; % 'train' or 'eval'
if ~exist(datasetFolder, 'dir')
    mkdir(datasetFolder);
end

c = parcluster('local');
c.NumWorkers = maxNumCompThreads;
poolobj = gcp('nocreate');
if isempty(poolobj)
    parpool(c, c.NumWorkers);
end
disp(['Start ',num2str(c.NumWorkers),' parallel works']);

sigma_d = 0.5;
grid_size_list = [6, 8, 16, 24];

parfor i = 1:batch_size_1
    sigma_r = 1.1;
    j = mod(i, length(grid_size_list)) + 1;
    grid_size = grid_size_list(j);
    numSpeckle = NUMSPECKLE;

    [ref, spotCenters] = generate_ref(imageSize + 2 * padding, numSpeckle, sigma_r);

    deformation = deform(imageSize + 2 * padding, datasetFolder, grid_size, sigma_d);
    ref = 255 * (mat2gray(ref));
    tar = warp_img(ref, deformation, datasetFolder, i-1);

    myparamnoise = paramnoise('G',0.02);
    ref = double(addnoise(myparamnoise, 8, ref));
    tar = double(addnoise(myparamnoise, 8, tar));
    
    ref = uint8(255 * mat2gray(ref));
    tar = uint8(255 * mat2gray(tar));

    binname_original = sprintf('%s/ref_%04d.bin', datasetFolder, i-1);
    binname_displaced = sprintf('%s/tar_%04d.bin', datasetFolder, i-1);
    write_bin(ref(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1) ...
        , binname_original)
    write_bin(tar(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1) ...
        , binname_displaced)

    fname_displace_x = sprintf('%s/u_%04d.bin', datasetFolder, i-1);
    fname_displace_y = sprintf('%s/v_%04d.bin', datasetFolder, i-1);
    fname_displace_z = sprintf('%s/w_%04d.bin', datasetFolder, i-1);

    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 1) ...
        , fname_displace_x);
    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 2) ...
        , fname_displace_y);
    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 3) ...
        , fname_displace_z);
    if mod(i, 64) == 0
        disp(['processing:',num2str(i / batch_size_total * 100),'%'])
    end
end

sigma_d = 3.5;
grid_size_list = [48, 64, 96];

parfor i = 1:batch_size_2  
    sigma_r = 1.1;
    j = mod(i, length(grid_size_list)) + 1;
    grid_size = grid_size_list(j);
    numSpeckle = NUMSPECKLE;

    [ref, spotCenters] = generate_ref(imageSize + 2 * padding, numSpeckle, sigma_r);

    deformation = deform(imageSize + 2 * padding, datasetFolder, grid_size, sigma_d);
    ref = 255 * (mat2gray(ref));
    tar = warp_img(ref, deformation, datasetFolder, i-1);

    myparamnoise = paramnoise('G',0.02);
    ref = double(addnoise(myparamnoise, 8, ref));
    tar = double(addnoise(myparamnoise, 8, tar));
    
    ref = uint8(255 * mat2gray(ref));
    tar = uint8(255 * mat2gray(tar));

    binname_original = sprintf('%s/ref_%04d.bin', datasetFolder, i-1+batch_size_1);
    binname_displaced = sprintf('%s/tar_%04d.bin', datasetFolder, i-1+batch_size_1);
    write_bin(ref(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1) ...
        , binname_original)
    write_bin(tar(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1) ...
        , binname_displaced)

    fname_displace_x = sprintf('%s/u_%04d.bin', datasetFolder, i-1+batch_size_1);
    fname_displace_y = sprintf('%s/v_%04d.bin', datasetFolder, i-1+batch_size_1);
    fname_displace_z = sprintf('%s/w_%04d.bin', datasetFolder, i-1+batch_size_1);

    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 1) ...
        , fname_displace_x);
    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 2) ...
        , fname_displace_y);
    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 3) ...
        , fname_displace_z);
    if mod(i, 64) == 0
        disp(['processing:',num2str((i + batch_size_1) / batch_size_total * 100),'%'])
    end
end


batch_size_total = 320;
batch_size_1 = 160;
batch_size_2 = batch_size_total - batch_size_1;

datasetFolder = 'eval'; % 'train' or 'eval'
if ~exist(datasetFolder, 'dir')
    mkdir(datasetFolder);
end

sigma_d = 0.5;
grid_size_list = [6, 8, 16, 24];

parfor i = 1:batch_size_1
    sigma_r = 1.1;
    j = mod(i, length(grid_size_list)) + 1;
    grid_size = grid_size_list(j);
    numSpeckle = NUMSPECKLE;

    [ref, spotCenters] = generate_ref(imageSize + 2 * padding, numSpeckle, sigma_r);

    deformation = deform(imageSize + 2 * padding, datasetFolder, grid_size, sigma_d);
    ref = 255 * (mat2gray(ref));
    tar = warp_img(ref, deformation, datasetFolder, i-1);

    myparamnoise = paramnoise('G',0.02);
    ref = double(addnoise(myparamnoise, 8, ref));
    tar = double(addnoise(myparamnoise, 8, tar));
    
    ref = uint8(255 * mat2gray(ref));
    tar = uint8(255 * mat2gray(tar));

    binname_original = sprintf('%s/ref_%04d.bin', datasetFolder, i-1);
    binname_displaced = sprintf('%s/tar_%04d.bin', datasetFolder, i-1);
    write_bin(ref(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1) ...
        , binname_original)
    write_bin(tar(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1) ...
        , binname_displaced)

    fname_displace_x = sprintf('%s/u_%04d.bin', datasetFolder, i-1);
    fname_displace_y = sprintf('%s/v_%04d.bin', datasetFolder, i-1);
    fname_displace_z = sprintf('%s/w_%04d.bin', datasetFolder, i-1);

    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 1) ...
        , fname_displace_x);
    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 2) ...
        , fname_displace_y);
    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 3) ...
        , fname_displace_z);
    if mod(i, 64) == 0
        disp(['processing:',num2str(i / batch_size_total * 100),'%'])
    end
end

sigma_d = 3.5;
grid_size_list = [48, 64, 96];

parfor i = 1:batch_size_2  
    sigma_r = 1.1;
    j = mod(i, length(grid_size_list)) + 1;
    grid_size = grid_size_list(j);
    numSpeckle = NUMSPECKLE;

    [ref, spotCenters] = generate_ref(imageSize + 2 * padding, numSpeckle, sigma_r);

    deformation = deform(imageSize + 2 * padding, datasetFolder, grid_size, sigma_d);
    ref = 255 * (mat2gray(ref));
    tar = warp_img(ref, deformation, datasetFolder, i-1);

    myparamnoise = paramnoise('G',0.02);
    ref = double(addnoise(myparamnoise, 8, ref));
    tar = double(addnoise(myparamnoise, 8, tar));
    
    ref = uint8(255 * mat2gray(ref));
    tar = uint8(255 * mat2gray(tar));

    binname_original = sprintf('%s/ref_%04d.bin', datasetFolder, i-1+batch_size_1);
    binname_displaced = sprintf('%s/tar_%04d.bin', datasetFolder, i-1+batch_size_1);
    write_bin(ref(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1) ...
        , binname_original)
    write_bin(tar(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1) ...
        , binname_displaced)

    fname_displace_x = sprintf('%s/u_%04d.bin', datasetFolder, i-1+batch_size_1);
    fname_displace_y = sprintf('%s/v_%04d.bin', datasetFolder, i-1+batch_size_1);
    fname_displace_z = sprintf('%s/w_%04d.bin', datasetFolder, i-1+batch_size_1);

    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 1) ...
        , fname_displace_x);
    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 2) ...
        , fname_displace_y);
    write_bin(deformation(padding : padding + imageSize(1) - 1, padding : padding + imageSize(2) - 1, padding : padding + imageSize(3) - 1, 3) ...
        , fname_displace_z);
    if mod(i, 64) == 0
        disp(['processing:',num2str((i + batch_size_1) / batch_size_total * 100),'%'])
    end
end
