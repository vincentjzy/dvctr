function mat = read_bin(filename)
    fileID = fopen(filename, 'r');
    if fileID == -1
        error('Can not open file: %s', filename);
    end
    if fread(fileID, 1, 'int') ~= 3
        frewind(fileID)
        dims = fread(fileID, 3, 'int');
        height = dims(1);
        width = dims(2);
        depth = dims(3);
    
        list = fread(fileID, height * width * depth, 'float');
        mat = reshape(list, height, width, depth);
        fclose(fileID);
    else
        frewind(fileID)
        dims = fread(fileID, 2, 'int');
        len = dims(2);
        list = fread(fileID, 3*len, 'float');
        mat = reshape(list, len, 3);
    end
end

