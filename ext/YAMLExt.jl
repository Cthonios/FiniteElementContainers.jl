module YAMLExt

import FiniteElementContainers as FEC
import YAML

function FEC.InputFileParser._parse_yaml_file(input_file::String)
    return YAML.load_file(input_file, YAML.StaticConstructor())
end

end # module
