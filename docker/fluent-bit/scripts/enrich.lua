-- Cache container_id → name so config.v2.json is only opened once per container.
local name_cache = {}

function enrich(tag, timestamp, record)
    local container_id = tag:match("^docker%.(.+)$")
    if not container_id then
        return 0, timestamp, record
    end

    local name = name_cache[container_id]
    if not name then
        local path = "/var/lib/docker/containers/" .. container_id .. "/config.v2.json"
        local f = io.open(path, "r")
        if f then
            local content = f:read("*all")
            f:close()
            name = content:match('"Name":"/([^"]+)"')
            if name then
                name_cache[container_id] = name
            end
        end
    end

    record["container_name"] = name or container_id:sub(1, 12)
    return 1, timestamp, record
end
