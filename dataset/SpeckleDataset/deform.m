function deformation = deform(imageSize, fname_displacement, grid_size, sigma_d)
    if strcmp(fname_displacement,'../dataset/train') | strcmp(fname_displacement,'../dataset/eval') 
        deformation = trainfunction(imageSize, grid_size, sigma_d);
    elseif strcmp(fname_displacement,'rotation')
        deformation = rotation(imageSize, pi/36);
    else
        deformation = trainfunction(imageSize, grid_size, sigma_d);
    end

end
