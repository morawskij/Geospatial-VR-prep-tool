import glob
from osgeo import gdal, ogr, osr
import numpy as np
import operator
import os
from PIL import Image
import json
from tqdm import tqdm
from scipy.ndimage import zoom

class georaster:
    def __init__(self, file_path):
        self.file_path = file_path
        gdal.UseExceptions()
        self.dataset = gdal.OpenEx(file_path)
        
        self.crs = osr.SpatialReference()
        self.crs.ImportFromWkt(self.dataset.GetProjection())
        
        self.calculate_extent()

        self.data = self.dataset.ReadAsArray()
        # Get NoData value from the raster band
        band = self.dataset.GetRasterBand(1)
        self.nodata_value = band.GetNoDataValue()
        if len(self.data.shape)==2:
            self.x, self.y = self.data.shape
            self.bands = 1
        else:
            self.bands, self.x, self.y = self.data.shape     
        self.pyramid_levels = int(np.ceil(max(0,np.log2(max(self.x/256, self.y/256)))+1))

    def calculate_extent(self):
        geotransform = self.dataset.GetGeoTransform()
        width = self.dataset.RasterXSize
        height = self.dataset.RasterYSize
        
        minx = geotransform[0]
        maxx = geotransform[0] + geotransform[1] * width
        maxy = geotransform[3]
        miny = geotransform[3] + geotransform[5] * height
        
        self.resX=abs(geotransform[1])
        self.resY=abs(geotransform[5])
        self.extent = Extent(minx, maxx, miny, maxy)

    def reproject_extent(self, reference_crs):
        ref_crs = osr.SpatialReference()
        ref_crs.SetFromUserInput(reference_crs)
        
        if not self.crs.IsSame(ref_crs):
            transform = osr.CoordinateTransformation(self.crs, ref_crs)
            
            corners = [(self.extent.W, self.extent.S), (self.extent.E, self.extent.S), (self.extent.W, self.extent.N), (self.extent.E, self.extent.N)]
            
            transformed_corners = [transform.TransformPoint(x, y)[:2] for x, y in corners]

            xs = [point[0] for point in transformed_corners]
            ys = [point[1] for point in transformed_corners]
            self.extent.W = min(xs)
            self.extent.E = max(xs)
            self.extent.S = min(ys)
            self.extent.N = max(ys)

class DEM (georaster):
    def __init__(self, file_path, export_folder):
        super().__init__(file_path)
        if (self.x%256==1 and self.y%256==1 and self.pyramid_levels>1):
            self.pyramid_levels-=1
        """
        self.E-=self.resX/2.0
        self.W+=self.resX/2.0
        self.N+=self.resY/2.0
        self.S-=self.resY/2.0
        """ 
        self.mid_h = float(np.nanmean(self.data))
        
        if self.nodata_value is not None:
            self.data = np.where(self.data == self.nodata_value, self.mid_h, self.data)
        else:
            # Fallback to NaN if NoData value is not defined
            self.data = np.where(np.isnan(self.data), self.mid_h, self.data)
        self.pyramid_extent = Extent(self.extent.W, self.extent.W+self.resX*(2**(self.pyramid_levels+7)+1) , self.extent.S, self.extent.S+self.resY*(2**(self.pyramid_levels+7)+1))
        self.export_folder=export_folder

    def prepare(self,level_limiter=None):
        self.generate_tiles(self.export_folder,level_limiter=level_limiter)
        self.export_metadata(self.export_folder + "/dem_metadata.json")

    def generate_tiles(self,export_folder,level_limiter=None):
        if level_limiter is None:
            level_limiter = self.pyramid_levels
        for level in range(min(self.pyramid_levels,level_limiter)):
            print(f"Generating level {level}")
            step = 2**(self.pyramid_levels-level-1)
            os.makedirs(export_folder + f"/{level}", exist_ok=True)
            for x in range(int(1+self.x/(step*256))):
                for y in range(int(1+self.y/(step*256))):
                    temp_tile = tile(export_folder,level,y,x,self.mid_h)
                    max_x=min(self.x//step,(x+1)*256+1)
                    max_y=min(self.y//step,(y+1)*256+1)
                    x_stopper = self.x-max_x*step-1
                    if x_stopper >= 0:
                        temp_tile.data[:max_x-x*256,:max_y-y*256] = self.data[self.x-x*256*step-1:x_stopper:-step,y*256*step:max_y*step:step]
                    else:
                        temp_tile.data[:max_x-x*256,:max_y-y*256] = self.data[self.x-x*256*step-1::-step,y*256*step:max_y*step:step]
                    temp_tile.export()

    def export_metadata(self,metadata_path):
            metadata = {
                "width": int(self.y),
                "height": int(self.x),
                "mid_h": self.mid_h,
                "h_range": float(np.nanmax(self.data) - np.nanmin(self.data)),
                "pyramid_levels": int(self.pyramid_levels),
                "dem_resolution_x": float(abs(self.resX)),
                "dem_resolution_y": float(abs(self.resY)),
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=4)

class tile:
    def __init__(self,export_folder,level,x,y,mid_h):
        self.data = np.full((257,257), mid_h, dtype=np.float32)
        self.export_folder = export_folder
        self.level = level
        self.x = x
        self.y = y

    def export(self):
        output_path = self.export_folder + "/" + str(self.level) + "/" + str(self.x) + "_" + str(self.y) + ".bytes"
        self.data.tofile(output_path)            

class Extent:
    def __init__(self,W,E,S,N):
        self.W = W
        self.E = E
        self.S = S
        self.N = N

    def __str__(self):
        return "W: " + str(self.W) + "E: " + str(self.E) + "S: " + str(self.S) + "N: " + str(self.N)

    def check_overlap(self,other_extent):
        return self.W < other_extent.E and self.E > other_extent.W and self.S < other_extent.N and self.N > other_extent.S

    def get_overlap(self,other_extent):
        return Extent(
            max(self.W, other_extent.W),
            min(self.E, other_extent.E),
            max(self.S, other_extent.S),
            min(self.N, other_extent.N)
        )

class Texture (georaster):
    def __init__(self, file_path,reference_dem,number,manual_nodata=None):
        super().__init__(file_path)
        self.reference_dem = reference_dem
        self.pyramid_levels = int(np.ceil(max(0,np.log2(max(self.x*((reference_dem.extent.E-reference_dem.extent.W)/(self.extent.E-self.extent.W))/256, self.y*((reference_dem.extent.N-reference_dem.extent.S)/(self.extent.N-self.extent.S))/256)))+1))
        self.number = number
        self.name = os.path.basename(file_path)
        self.reproject_extent(self.reference_dem.crs.ExportToWkt())
        self.extent.W = max(self.extent.W,self.reference_dem.extent.W)
        self.extent.E = min(self.extent.E,self.reference_dem.extent.E)
        self.extent.S = max(self.extent.S,self.reference_dem.extent.S)
        self.extent.N = min(self.extent.N,self.reference_dem.extent.N)
        if manual_nodata is not None:
            self.nodata_value = manual_nodata
        # Store nodata mask before conversion
        if self.nodata_value is not None:
            if len(self.data.shape) == 2:
                self.nodata_mask = (self.data == self.nodata_value)
            else:
                self.nodata_mask = np.any(self.data == self.nodata_value, axis=0)
        else:
            self.nodata_mask = np.zeros(self.data.shape[1:] if len(self.data.shape) == 3 else self.data.shape, dtype=bool)
        
        # Convert to uint8 and rescale to 0-255 range once at initialization
        if len(self.data.shape) == 2:
            data_min, data_max = self.data.min(), self.data.max()
            if data_max > data_min:
                self.data = ((self.data - data_min) / (data_max - data_min) * 255).astype(np.uint8)
            else:
                self.data = np.zeros_like(self.data, dtype=np.uint8)
        else:
            data_uint8 = np.zeros_like(self.data, dtype=np.uint8)
            for i in range(self.data.shape[0]):
                band = self.data[i]
                band_min, band_max = band.min(), band.max()
                if band_max > band_min:
                    data_uint8[i] = ((band - band_min) / (band_max - band_min) * 255).astype(np.uint8)
                else:
                    data_uint8[i] = np.zeros_like(band, dtype=np.uint8)
            self.data = data_uint8

    def export_metadata(self):
        metadata_path = f"{self.reference_dem.export_folder}/texture_{self.number}_metadata.json"
        metadata = {
                "name": self.name,
                "pyramid_levels": int(self.pyramid_levels),
                "bands": int(self.bands),
                "west": float((self.extent.W-self.reference_dem.pyramid_extent.W)/(self.reference_dem.pyramid_extent.E-self.reference_dem.pyramid_extent.W)),
                "east": float((self.extent.E-self.reference_dem.pyramid_extent.W)/(self.reference_dem.pyramid_extent.E-self.reference_dem.pyramid_extent.W)),
                "south": float((self.extent.S-self.reference_dem.pyramid_extent.S)/(self.reference_dem.pyramid_extent.N-self.reference_dem.pyramid_extent.S)),
                "north": float((self.extent.N-self.reference_dem.pyramid_extent.S)/(self.reference_dem.pyramid_extent.N-self.reference_dem.pyramid_extent.S)),
            }
            
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)

    def export_cropped(self, output_path, crop_extent, window_size=(256, 256), nodata_value=0):
        """
        Export texture cropped to specified extent, resampled to window size.
        Areas outside the texture extent or with nodata values have alpha=0.
        
        Args:
            output_path: Path to save the output image
            crop_extent: Extent object defining the crop area (W, E, S, N)
            window_size: Tuple (width, height) for output image size
            nodata_value: Value to use for areas outside texture extent
        """
        if crop_extent.check_overlap(self.extent):
            for i in range(int(np.ceil(self.bands/3))):
                intersect = crop_extent.get_overlap(self.extent)
                
                # Initialize output with RGBA (4 channels)
                output_data = np.zeros((window_size[1], window_size[0], 4), dtype=np.uint8)

                # Convert geographic coordinates to pixel coordinates
                px_W = int((intersect.W - self.extent.W) / self.resX)
                px_E = int((intersect.E - self.extent.W) / self.resX)
                px_S = int((self.extent.N - intersect.S) / self.resY)
                px_N = int((self.extent.N - intersect.N) / self.resY)
                
                # Clamp to valid pixel range
                px_W = max(0, min(px_W, self.dataset.RasterXSize))
                px_E = max(0, min(px_E, self.dataset.RasterXSize))
                px_S = max(0, min(px_S, self.dataset.RasterYSize))
                px_N = max(0, min(px_N, self.dataset.RasterYSize))
                
                # Extract the intersecting region
                if len(self.data.shape) == 2:
                    cropped_data = self.data[px_N:px_S, px_W:px_E]
                    cropped_mask = self.nodata_mask[px_N:px_S, px_W:px_E]
                else:
                    cropped_data = self.data[3*i:min(self.bands,3*(i+1)), px_N:px_S, px_W:px_E]
                    cropped_mask = self.nodata_mask[px_N:px_S, px_W:px_E]
                
                # Calculate where this intersection should be placed in the output window
                crop_width = crop_extent.E - crop_extent.W
                crop_height = crop_extent.N - crop_extent.S
                
                # Calculate proportional position in output window
                out_px_W = int(((intersect.W - crop_extent.W) / crop_width) * window_size[0])
                out_px_E = int(((intersect.E - crop_extent.W) / crop_width) * window_size[0])
                out_px_S = int(((crop_extent.N - intersect.N) / crop_height) * window_size[1])
                out_px_N = int(((crop_extent.N - intersect.S) / crop_height) * window_size[1])

                # Resample cropped data to fit the output region
                if cropped_data.size > 0:
                    if len(self.data.shape) == 2:
                        target_shape = (out_px_N - out_px_S, out_px_E - out_px_W)
                        zoom_factors = (target_shape[0] / cropped_data.shape[0], target_shape[1] / cropped_data.shape[1])
                        resampled = zoom(cropped_data.astype(np.float32), zoom_factors, order=1, mode='constant', cval=nodata_value).astype(np.uint8)
                        resampled_mask = zoom(cropped_mask.astype(np.float32), zoom_factors, order=0, mode='nearest') > 0.5
                        # Place in RGB channels (grayscale to RGB)
                        output_data[out_px_S:out_px_N, out_px_W:out_px_E, 0] = resampled
                        output_data[out_px_S:out_px_N, out_px_W:out_px_E, 1] = resampled
                        output_data[out_px_S:out_px_N, out_px_W:out_px_E, 2] = resampled
                        # Set alpha to 255 for valid data, 0 for nodata
                        output_data[out_px_S:out_px_N, out_px_W:out_px_E, 3] = np.where(resampled_mask, 0, 255).astype(np.uint8)
                    else:
                        target_shape = (self.data.shape[0], out_px_N - out_px_S, out_px_E - out_px_W)
                        zoom_factors = (1, target_shape[1] / cropped_data.shape[1], target_shape[2] / cropped_data.shape[2])
                        resampled = zoom(cropped_data.astype(np.float32), zoom_factors, order=1, mode='constant', cval=nodata_value).astype(np.uint8)
                        resampled_mask = zoom(cropped_mask.astype(np.float32), zoom_factors[1:], order=0, mode='nearest') > 0.5

                        # Place in RGB channels
                        delimiter = min(self.bands,3*(i+1))-3*i
                        for j in range(delimiter):
                            output_data[out_px_S:out_px_N, out_px_W:out_px_E, j] = resampled[j]
                        for j in range(delimiter,3):
                            output_data[out_px_S:out_px_N, out_px_W:out_px_E, j] = resampled[delimiter-1]
                        # Set alpha to 255 for valid data, 0 for nodata
                        output_data[out_px_S:out_px_N, out_px_W:out_px_E, 3] = np.where(resampled_mask, 0, 255).astype(np.uint8)
            
                # Save as RGBA image
                img = Image.fromarray(output_data, mode='RGBA')
                if i==0:
                    img.save(output_path)
                else:
                    img.save(output_path[:-4]+"_{}.png".format(i))
            return True
        else:
            return False

class TextureFamily:
    def __init__(self,texture_file_list, reference_dem, export_folder,manual_nodata=None):
        if manual_nodata is None:
            manual_nodata = [None]*len(texture_file_list)
        self.textures = []
        self.reference_dem = reference_dem
        for i,texture_file in enumerate(texture_file_list):
            self.textures.append(Texture(texture_file, self.reference_dem, i,manual_nodata=manual_nodata[i]))
        self.number_of_textures = i+1
        self.export_folder = export_folder
        self.scope_info = []
        for i in range(self.reference_dem.pyramid_levels):
            self.scope_info.append([0,0,2**i,2**i])

    def recursive_pyramid_generation(self,level=0,x=0,y=0,textures_to_be_treated=None,level_limiter=None):
        if textures_to_be_treated is None:
            textures_to_be_treated = list(range(len(self.textures)))
        os.makedirs(self.export_folder + f"/{level}", exist_ok=True)
        alpha1 = x/2**level
        alpha2 = alpha1+1/2**level
        beta1 = y/2**level
        beta2 = beta1+1/2**level
        W = self.reference_dem.extent.W*(1-alpha1)+self.reference_dem.pyramid_extent.E*alpha1
        E = self.reference_dem.extent.W*(1-alpha2)+self.reference_dem.pyramid_extent.E*alpha2
        S = self.reference_dem.extent.S*(1-beta1)+self.reference_dem.pyramid_extent.N*beta1
        N = self.reference_dem.extent.S*(1-beta2)+self.reference_dem.pyramid_extent.N*beta2
        progression_needed = False
        cropping_extent=Extent(W,E,S,N)
        for i in textures_to_be_treated.copy():
            tex = self.textures[i]
            new_flag = level < tex.pyramid_levels-1
            succeesul_generation = tex.export_cropped(self.export_folder+ "/" + str(level) + "/" + str(x) + "_" + str(y) + "_"+ str(i) + ".png",cropping_extent)
            if succeesul_generation:
                if level<len(self.scope_info):
                    self.scope_info[level] = [min(x,self.scope_info[level][0]),min(y,self.scope_info[level][1]),max(x+1,self.scope_info[level][2]),max(y+1,self.scope_info[level][3])]
                else:
                    self.scope_info.append([x,y,x+1,y+1])
            if not new_flag:
                textures_to_be_treated.remove(i)
            progression_needed = progression_needed or new_flag           
        if progression_needed:
            if level_limiter is None or level+1 != level_limiter:
                for i in range(2):
                    for j in range(2):
                        self.recursive_pyramid_generation(level=level+1,x=2*x+i,y=2*y+j,textures_to_be_treated=textures_to_be_treated.copy(),level_limiter=level_limiter)

    def get_coverage_matrix(self):
        matrix = []
        for i in range(self.number_of_textures):
            for j in range(self.number_of_textures):
                matrix.append(self.textures[j].extent.W >= self.textures[i].extent.W and self.textures[j].extent.E <= self.textures[i].extent.E and self.textures[j].extent.S >= self.textures[i].extent.S and self.textures[j].extent.N <= self.textures[i].extent.N)
        return matrix

    def export_metadata(self):
        flattened=[]
        for y in self.scope_info:
            for x in y:
                flattened.append(x)
        metadata_path = f"{self.reference_dem.export_folder}/texture_family_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump({"levelRanges": flattened, "coverageMatrix": self.get_coverage_matrix()}, f, indent=4)

def prepare_for_unity(data_folder="PeaceVallis",outputs_folder="/home/kuba/Unity/VR-GIS/VR-GIS/NewUnityProject/Projects/",texture_manual_nodata=None):
    level_limiter=None#10#8#
    outputs_folder = outputs_folder + data_folder
    os.makedirs(outputs_folder, exist_ok=True)
    folder_path="./Projects/" + data_folder
    DEM_file=folder_path + "/DEM.tif"
    texture_files = glob.glob(folder_path + "/Textures/*.tif")
    dem = DEM(DEM_file, outputs_folder)
    dem.prepare(level_limiter=level_limiter)
    textures = TextureFamily(texture_files,dem,outputs_folder,manual_nodata=texture_manual_nodata)
    textures.recursive_pyramid_generation(level_limiter=level_limiter)
    for tex in textures.textures:
        tex.export_metadata()
    textures.export_metadata()

if __name__ == "__main__":
    prepare_for_unity(data_folder="Chuntiva")
    prepare_for_unity(texture_manual_nodata=[None,0,None,None])
    prepare_for_unity(data_folder="Antarctica")
