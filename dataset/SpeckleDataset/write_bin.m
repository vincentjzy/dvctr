function write_bin(mat,filename)
    if length(size(mat)) == 3
        [height, width, depth] = size(mat);
        list = reshape(mat, 1, height * width * depth);
        filrID = fopen(filename, 'w');
        fwrite(filrID, [height, width, depth], 'int');
        fwrite(filrID, list, 'float');
        fclose(filrID);
    elseif length(size(mat)) == 2
        len = length(mat);
        list = reshape(mat, 1, 3*len);
        filrID = fopen(filename, 'w');
        fwrite(filrID, [3, len], 'int');
        fwrite(filrID, list, 'float');
        fclose(filrID);
    end
end
