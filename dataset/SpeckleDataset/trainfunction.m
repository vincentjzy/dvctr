function deformation_cropped = trainfunction(imageSize, gridSize, sigma_d)
    fullSize = 256;
    
    [x_full, y_full, z_full] = ndgrid(1:fullSize, 1:fullSize, 1:fullSize);
    
    h_thin = ceil(fullSize / gridSize);
    w_thin = ceil(fullSize / gridSize);
    d_thin = ceil(fullSize / gridSize);
    
    x_thin = linspace(1, fullSize, h_thin);
    y_thin = linspace(1, fullSize, w_thin);
    z_thin = linspace(1, fullSize, d_thin);
    
    gDeform = sigma_d * randn([h_thin, w_thin, d_thin, 3]);
    gDeform(:, :, :, 3) = (sigma_d / 4) * randn([h_thin, w_thin, d_thin, 1]);

    deformation_full = zeros(fullSize, fullSize, fullSize, 3);
    deformation_full(:,:,:,1) = interpn(x_thin, y_thin, z_thin, gDeform(:,:,:,1), x_full, y_full, z_full, 'cubic');
    deformation_full(:,:,:,2) = interpn(x_thin, y_thin, z_thin, gDeform(:,:,:,2), x_full, y_full, z_full, 'cubic');
    deformation_full(:,:,:,3) = interpn(x_thin, y_thin, z_thin, gDeform(:,:,:,3), x_full, y_full, z_full, 'cubic');
    
    center_full = floor((fullSize+1)/2);

    start_x = center_full - floor(imageSize(1)/2);
    start_y = center_full - floor(imageSize(2)/2);
    start_z = center_full - floor(imageSize(3)/2);

    end_x = start_x + imageSize(1) - 1;
    end_y = start_y + imageSize(2) - 1;
    end_z = start_z + imageSize(3) - 1;
    
    deformation_cropped = deformation_full(start_x:end_x, start_y:end_y, start_z:end_z, :);
end

