function tar = warp_img(ref, deformation, fname_displacement, i)
    [h, w, d] = size(ref);
    ref = double(ref);
    contrast = max(ref(:));
    [x_mesh, y_mesh, z_mesh] = ndgrid(1 : h, 1 : w, 1 : d);

    x_warp = x_mesh + deformation(:,:,:,1);
    y_warp = y_mesh + deformation(:,:,:,2);
    z_warp = z_mesh + deformation(:,:,:,3);

    u_int = griddata(x_warp, y_warp, z_warp, deformation(:,:,:,1), x_mesh, y_mesh, z_mesh, 'linear');
    v_int = griddata(x_warp, y_warp, z_warp, deformation(:,:,:,2), x_mesh, y_mesh, z_mesh, 'linear');
    w_int = griddata(x_warp, y_warp, z_warp, deformation(:,:,:,3), x_mesh, y_mesh, z_mesh, 'linear');

    x_int = x_mesh - u_int;
    y_int = y_mesh - v_int;
    z_int = z_mesh - w_int;

    tar = interpn(x_mesh, y_mesh, z_mesh, double(ref), x_int, y_int, z_int, 'spline', 0);
    tar = (tar - min(tar(:))) / (max(tar(:)) - min(tar(:))) * contrast;
    tar = uint8(tar);
end