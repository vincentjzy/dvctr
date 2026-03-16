function g = gaussianFunc(x, y, z, mu, sigma)
    d1 = 1;
    d2 = 1;
    d3 = 1; % 0.03 for elongated speckle, 1 for spherical speckle
    sigma = (sigma - 0.1) + 0.2 * rand;
    g = exp(-(d1 * (x - mu(1)).^2 + d2 * (y - mu(2)).^2 + d3 * (z - mu(3)).^2) / (2 * sigma^2));
end
