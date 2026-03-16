function deformation=rotation(imagesize,angle)
    [x, y, ~] = ndgrid(1:imagesize(1), 1:imagesize(2), 1:imagesize(3));
    deformation(:,:,:,1) = (x - (imagesize(1)+1) / 2) * cos(angle) - (y - (imagesize(2)+1) / 2) * sin(angle) - (x - (imagesize(1)+1) / 2);
    deformation(:,:,:,2) = (y - (imagesize(2)+1) / 2) * cos(angle) + (x - (imagesize(1)+1) / 2) * sin(angle) - (y - (imagesize(2)+1) / 2);
    deformation(:,:,:,3) = zeros(imagesize);
end