function [gaussianImage3D_original, spotCenters] = generate_ref(imageSize, numSpeckle,sigma)
    
    j = 1;
    spotCenters = zeros(numSpeckle, 3);
    
    gaussianImage3D_original = zeros(imageSize);
    
    while j <= numSpeckle
        newSpot = [rand * imageSize(1), rand * imageSize(2), (imageSize(3)/2+0.5)+(rand-0.5)*imageSize(3)/4];

        if ~ismember(newSpot, spotCenters, 'rows')
            spotCenters(j, :) = newSpot;
            j = j + 1;
        end
    end

    [x, y, z] = ndgrid(1:imageSize(1), 1:imageSize(2), 1:imageSize(3));
    
    for j = 1:numSpeckle
        mu = spotCenters(j, :);
        gaussianImage3D_original = gaussianImage3D_original + gaussianFunc(x, y, z, mu, sigma);
    end
end