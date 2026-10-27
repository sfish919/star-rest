# intensification_fuzzer.py
import aiohttp
import asyncio
import json
import random
import string
import copy
import re
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse, quote, unquote

# --------------------------
# Utilities / Value Providers
# --------------------------

def random_string(n=6):
    return ''.join(random.choices(string.ascii_letters + string.digits, k=n))

def random_int(a=0, b=9999):
    return random.randint(a, b)

def random_float():
    return random.random() * 1000

def random_bool():
    return random.choice([True, False])

def random_value_for_type(t):
    if t == "string":
        return random_string(6)
    if t == "int":
        return random_int()
    if t == "float":
        return random_float()
    if t == "bool":
        return random_bool()
    if t == "array":
        return [random_string(3) for _ in range(3)]
    if t == "object":
        return {"x": random_string(3)}
    return random_string(6)

def random_value_different_type():
    choices = [
        lambda: random_int(),
        lambda: random_float(),
        lambda: ''.join(random.choices(string.ascii_lowercase, k=6)),
        lambda: True,
        lambda: None,
        lambda: [1,2,3],
        lambda: {"a":1}
    ]
    return random.choice(choices)()

def random_value_like(v):
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + random.randint(1, 100)
    if isinstance(v, float):
        return v + random.random()
    if isinstance(v, str):
        return v + random.choice(string.ascii_letters)
    if isinstance(v, list):
        return v + [random_string(3)]
    if isinstance(v, dict):
        new = dict(v)
        new["_fuzz"] = random_string(3)
        return new
    return random_value_different_type()

# simple heuristic to detect UUID in path segment
UUID_RE = re.compile(r'^[0-9a-fA-F]{8}\b-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$')

def is_path_param_segment(seg):
    if seg.isdigit():
        return True
    if UUID_RE.match(seg):
        return True
    return False

# --------------------------
# Operation / Parameter model
# --------------------------

class Parameter:
    def __init__(self, name, value, required=False, ptype=None):
        self.name = name
        self.value = value
        self.required = required
        # ptype: "string", "int", "float", "bool", "array", "object"
        self.ptype = ptype or self.infer_type(value)
        # constraints placeholders
        self.enum_values = None
        self.min_length = None
        self.max_length = None
        self.minimum = None
        self.maximum = None

    def infer_type(self, v):
        if isinstance(v, bool):
            return "bool"
        if isinstance(v, int) and not isinstance(v, bool):
            return "int"
        if isinstance(v, float):
            return "float"
        if isinstance(v, list):
            return "array"
        if isinstance(v, dict):
            return "object"
        if isinstance(v, str):
            return "string"
        if v is None:
            return "string"
        return "string"

    def has_value(self):
        return self.value is not None

    def get_concrete_value(self):
        return self.value

    def set_value_manually(self, v):
        self.value = v
        self.ptype = self.infer_type(v)

    def set_value_with_provider(self, provider_type="random"):
        # provider_type ignored; mimic ParameterValueProviderType.ENUM_AND_EXAMPLE_PRIORITY or RANDOM
        if self.enum_values:
            # try not to pick enum
            self.value = random.choice(self.enum_values)
            self.ptype = self.infer_type(self.value)
            return
        # simple choice
        if self.ptype == "string":
            self.value = random_string(6)
        elif self.ptype == "int":
            self.value = random_int()
        elif self.ptype == "float":
            self.value = random_float()
        elif self.ptype == "bool":
            self.value = random_bool()
        elif self.ptype == "array":
            self.value = [random_string(3)]
        elif self.ptype == "object":
            self.value = {"x": random_string(3)}
        else:
            self.value = random_string(6)
        self.ptype = self.infer_type(self.value)

    def remove_value(self):
        self.value = None

    def is_required(self):
        return self.required

    def is_enum(self):
        return bool(self.enum_values)

    def get_enum_values(self):
        return self.enum_values or []

    # helper for number range "representable" values
    def minimum_representable(self):
        if self.ptype in ("int",):
            return -2**31
        if self.ptype in ("float",):
            return -1e308
        return None

    def maximum_representable(self):
        if self.ptype in ("int",):
            return 2**31 - 1
        if self.ptype in ("float",):
            return 1e308
        return None

    def __repr__(self):
        return f"Param({self.name}={self.value!r}, req={self.required}, type={self.ptype})"

class LeafParameter(Parameter):
    pass

# Operation represents a single HTTP request with parsed params
class Operation:
    def __init__(self, method, url, headers, body_raw):
        self.method = method.upper()
        self.url = url  # full url
        self.headers = dict(headers)
        self.body_raw = body_raw or ""
        # parse url parts
        parsed = urlparse(self.url)
        self.parsed = parsed
        self.path = parsed.path or "/"
        self.query = {k: v for k,v in parse_qs(parsed.query).items()}
        # normalize single values
        for k,v in list(self.query.items()):
            if isinstance(v, list) and len(v)==1:
                self.query[k] = v[0]
        # path params: detect segments that look like params and expose them
        self.path_segments = self.path.strip("/").split("/") if self.path.strip("/") != "" else []
        # build parameters lists
        self.query_params = []
        self.path_params = []
        self.json_body = None
        self.form_body = None
        self.body_params = []  # LeafParameter for json/form fields
        self._build_params()

    def _build_params(self):
        # query params
        self.query_params = []
        for k,v in self.query.items():
            p = LeafParameter(k, v, required=self._heuristic_required(k), ptype=guess_type_from_value(v))
            self.query_params.append(p)

        # path params: mark segments that look like parameters
        self.path_params = []
        for i, seg in enumerate(self.path_segments):
            if is_path_param_segment(seg):
                name = f"path_{i}"
                p = LeafParameter(name, seg, required=self._heuristic_required(name), ptype=guess_type_from_value(seg))
                self.path_params.append((i, p))

        # body parse
        ct = self.headers.get("Content-Type", "")
        if "application/json" in ct.lower() and self.body_raw:
            try:
                parsed = json.loads(self.body_raw)
                self.json_body = parsed
                if isinstance(parsed, dict):
                    self.body_params = []
                    for k,v in parsed.items():
                        p = LeafParameter(k, v, required=self._heuristic_required(k), ptype=guess_type_from_value(v))
                        # constraints not available - leave None
                        self.body_params.append(p)
                else:
                    # list or primitive - we treat body as single parameter
                    self.body_params = [LeafParameter("body", parsed, required=False, ptype=guess_type_from_value(parsed))]
            except:
                self.json_body = None
                self.body_params = []
        elif "application/x-www-form-urlencoded" in ct.lower() and self.body_raw:
            parsed = parse_qs(self.body_raw)
            # normalize
            form = {k:v[0] for k,v in parsed.items()}
            self.form_body = form
            self.body_params = []
            for k,v in form.items():
                p = LeafParameter(k, v, required=self._heuristic_required(k), ptype=guess_type_from_value(v))
                self.body_params.append(p)
        else:
            self.body_params = []

    def _heuristic_required(self, name):
        # heuristic: names containing "id" or "Id" or "Id" are required, or 'token' etc.
        low = name.lower()
        if "id" in low and len(low) <= 10:
            return True
        if low.endswith("id"):
            return True
        if "token" in low or "password" in low or "pass" in low:
            return True
        return False

    def get_leaves(self):
        # return all LeafParameter objects for operation
        leaves = []
        leaves.extend(self.query_params)
        leaves.extend([p for (_, p) in self.path_params])
        leaves.extend(self.body_params)
        return leaves

    def deep_clone(self):
        # Deep copy: clone the whole structure so modifications won't affect original
        clone = copy.deepcopy(self)
        # ensure parsed updated (deepcopy keeps objects) but fine
        return clone

    # helpers to update URL/body after mutation
    def rebuild_url_from_parts(self):
        # rebuild path from path_segments (in case path param changed)
        segs = list(self.path_segments)
        for idx, p in self.path_params:
            segs[idx] = str(p.get_concrete_value()) if p.get_concrete_value() is not None else ""
        path = "/" + "/".join([quote(s, safe='') for s in segs]) if segs else "/"
        # rebuild query
        qdict = {}
        for p in self.query_params:
            if p.has_value():
                qdict[p.name] = p.get_concrete_value()
        query = urlencode(qdict, doseq=True)
        # preserve scheme/host
        parsed = self.parsed
        new_parsed = parsed._replace(path=path, query=query)
        self.parsed = new_parsed
        self.url = urlunparse(new_parsed)
        self.path = path
        self.query = qdict

    def rebuild_body_from_params(self):
        ct = self.headers.get("Content-Type", "")
        if self.json_body is not None and "application/json" in ct.lower():
            # build dict from self.body_params if original json was dict
            obj = {}
            for p in self.body_params:
                if p.has_value():
                    obj[p.name] = p.get_concrete_value()
            self.body_raw = json.dumps(obj, ensure_ascii=False)
            self.json_body = obj
        elif self.form_body is not None and "application/x-www-form-urlencoded" in ct.lower():
            obj = {}
            for p in self.body_params:
                if p.has_value():
                    obj[p.name] = p.get_concrete_value()
            self.body_raw = urlencode(obj)
            self.form_body = obj
        # else: keep body_raw as-is

    def set_method(self, method):
        self.method = method.upper()

    def __repr__(self):
        return f"Operation({self.method} {self.url} headers={self.headers} body={self.body_raw})"

def guess_type_from_value(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int) and not isinstance(v, bool):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "string"

# --------------------------
# Mutator base classes
# --------------------------

class OperationMutator:
    def is_operation_mutable(self, operation: Operation) -> bool:
        raise NotImplementedError()

    def mutate(self, operation: Operation) -> Operation:
        raise NotImplementedError()

    def is_error_mutator(self) -> bool:
        return False

class ParameterMutator:
    def is_parameter_mutable(self, parameter: Parameter) -> bool:
        raise NotImplementedError()

    def mutate(self, parameter: Parameter) -> Parameter:
        raise NotImplementedError()

    def is_error_mutator(self) -> bool:
        return False

# --------------------------
# ParameterMutator implementations
# --------------------------

class MissingRequiredParameterMutator(ParameterMutator):
    def is_parameter_mutable(self, parameter: Parameter) -> bool:
        if not parameter.is_required():
            return False
        if isinstance(parameter, LeafParameter) and parameter.get_concrete_value() is None:
            return False
        return True

    def mutate(self, parameter: Parameter) -> Parameter:
        if self.is_parameter_mutable(parameter):
            if isinstance(parameter, LeafParameter):
                parameter.remove_value()
            else:
                parameter.remove_value()
        return parameter

    def is_error_mutator(self):
        return True

class WrongTypeParameterMutator(ParameterMutator):
    def is_parameter_mutable(self, parameter: Parameter) -> bool:
        return isinstance(parameter, LeafParameter) and parameter.get_concrete_value() is not None and parameter.ptype in ("string", "int", "float", "bool")

    def mutate(self, parameter: Parameter) -> Parameter:
        if not self.is_parameter_mutable(parameter):
            return parameter
        v = parameter.get_concrete_value()
        # Replace with different typed leaf parameter
        new_val = random_value_different_type()
        parameter.set_value_manually(new_val)
        return parameter

    def is_error_mutator(self):
        return True

class ConstraintViolationParameterMutator(ParameterMutator):
    def is_parameter_mutable(self, parameter: Parameter) -> bool:
        if parameter.get_concrete_value() is None:
            return False
        if isinstance(parameter, LeafParameter) and parameter.get_concrete_value() is None:
            return False
        # if enum
        if parameter.is_enum() and parameter.get_enum_values():
            return True
        # string length constraints
        if parameter.ptype == "string":
            if parameter.max_length is not None or (parameter.min_length is not None and parameter.min_length > 0):
                return True
        # number constraints
        if parameter.ptype in ("int", "float"):
            if parameter.minimum is not None or parameter.maximum is not None:
                return True
        return False

    def mutate(self, parameter: Parameter) -> Parameter:
        if not self.is_parameter_mutable(parameter):
            return parameter
        if parameter.is_enum() and parameter.get_enum_values():
            # set random unlikely value
            parameter.set_value_with_provider("random")
        elif parameter.ptype == "string":
            cur = parameter.get_concrete_value()
            if cur is None:
                cur = ""
            # change length outside constraints
            lengths = []
            if parameter.min_length is not None and parameter.min_length > 1:
                lengths.append(random.randint(0, max(0, parameter.min_length - 1)))
            if parameter.max_length is not None and parameter.max_length < (2**16):
                lengths.append(random.randint(parameter.max_length + 1, parameter.max_length + 10))
            if lengths:
                chosen = random.choice(lengths)
                if len(str(cur)) > chosen:
                    parameter.set_value_manually(str(cur)[:chosen])
                else:
                    parameter.set_value_manually(str(cur) + random_string(chosen - len(str(cur))))
        elif parameter.ptype in ("int", "float"):
            vals = []
            if parameter.minimum is not None:
                vals.append(parameter.minimum - 1)
            if parameter.maximum is not None:
                vals.append(parameter.maximum + 1)
            if vals:
                parameter.set_value_manually(random.choice(vals))
        else:
            # fallback random
            parameter.set_value_manually(random_value_for_type(parameter.ptype))
        return parameter

    def is_error_mutator(self):
        return True

class NumberOutOfBoundaryParameterMutator(ParameterMutator):
    def is_parameter_mutable(self, parameter: Parameter) -> bool:
        return parameter.ptype in ("int", "float") and parameter.get_concrete_value() is not None

    def mutate(self, parameter: Parameter) -> Parameter:
        if not self.is_parameter_mutable(parameter):
            return parameter
        if parameter.ptype == "int":
            if random.choice([True, False]):
                parameter.set_value_manually(parameter.minimum_representable() - 1)
            else:
                parameter.set_value_manually(parameter.maximum_representable() + 1)
        elif parameter.ptype == "float":
            if random.choice([True, False]):
                parameter.set_value_manually(-1e309)  # inf-like
            else:
                parameter.set_value_manually(1e309)
        return parameter

    def is_error_mutator(self):
        return True

class NumberBoundaryParameterMutator(ParameterMutator):
    def is_parameter_mutable(self, parameter: Parameter) -> bool:
        return parameter.ptype in ("int", "float") and parameter.get_concrete_value() is not None

    def mutate(self, parameter: Parameter) -> Parameter:
        if not self.is_parameter_mutable(parameter):
            return parameter
        if parameter.ptype == "int":
            if random.choice([True, False]):
                parameter.set_value_manually(parameter.minimum_representable())
            else:
                parameter.set_value_manually(parameter.maximum_representable())
        elif parameter.ptype == "float":
            if random.choice([True, False]):
                parameter.set_value_manually(-1e308)
            else:
                parameter.set_value_manually(1e308)
        return parameter

    def is_error_mutator(self):
        return False

# --------------------------
# OperationMutator implementations
# --------------------------

class AddParameterOperationMutator(OperationMutator):
    def is_operation_mutable(self, operation: Operation) -> bool:
        return len(self.find_addable_parameters(operation)) > 0

    def find_addable_parameters(self, operation: Operation):
        # addable: parameters which currently have no value (common in some ops). In our model, treat body/query fields with None value.
        return [p for p in operation.get_leaves() if not p.has_value()]

    def mutate(self, operation: Operation) -> Operation:
        mutated = operation.deep_clone()
        candidates = [p for p in mutated.get_leaves() if not p.has_value()]
        if not candidates:
            # if none, fallback: add a new query param
            parsed = mutated.parsed
            q = dict(mutated.query)
            k = "added_"+random_string(4)
            q[k] = "1"
            new_parsed = parsed._replace(query=urlencode(q))
            mutated.parsed = new_parsed
            mutated.url = urlunparse(new_parsed)
            return mutated
        p = random.choice(candidates)
        p.set_value_with_provider("enum_or_example")
        # update representations
        mutated.rebuild_url_from_parts()
        mutated.rebuild_body_from_params()
        return mutated

    def is_error_mutator(self):
        return False

class AddInvalidParameterOperationMutator(OperationMutator):
    def __init__(self, parameter_mutator: ParameterMutator):
        self.parameter_mutator = parameter_mutator

    def is_operation_mutable(self, operation: Operation) -> bool:
        return len(self.find_candidates(operation)) > 0

    def find_candidates(self, operation: Operation):
        # find addable parameters (no value) that parameter_mutator considers mutable if given a value
        candidates = [p for p in operation.get_leaves() if not p.has_value()]
        # filter by parameter mutator's is_parameter_mutable after assigning a sample value
        res = []
        for p in candidates:
            sample = copy.deepcopy(p)
            sample.set_value_with_provider("enum_or_example")
            if self.parameter_mutator.is_parameter_mutable(sample):
                res.append(p)
        return res

    def mutate(self, operation: Operation) -> Operation:
        mutated = operation.deep_clone()
        candidates = [p for p in mutated.get_leaves() if not p.has_value()]
        # filter by param mutator acceptance
        filtered = []
        for p in candidates:
            sample = copy.deepcopy(p)
            sample.set_value_with_provider("enum_or_example")
            if self.parameter_mutator.is_parameter_mutable(sample):
                filtered.append(p)
        if not filtered:
            # fallback: add a query param and then try mutate
            parsed = mutated.parsed
            q = dict(mutated.query)
            k = "added_inv_"+random_string(4)
            q[k] = "1"
            new_parsed = parsed._replace(query=urlencode(q))
            mutated.parsed = new_parsed
            mutated.url = urlunparse(new_parsed)
            mutated.rebuild_url_from_parts()
            return mutated

        p = random.choice(filtered)
        # set initial value then apply param mutator
        p.set_value_with_provider("enum_or_example")
        self.parameter_mutator.mutate(p)
        # tag not used, but we leave it as mutated
        mutated.rebuild_url_from_parts()
        mutated.rebuild_body_from_params()
        return mutated

    def is_error_mutator(self):
        return True

class RemoveParameterOperationMutator(OperationMutator):
    def find_removable(self, operation: Operation):
        return [p for p in operation.get_leaves() if p.has_value() and not p.is_required()]

    def is_operation_mutable(self, operation: Operation) -> bool:
        return len(self.find_removable(operation)) > 0

    def mutate(self, operation: Operation) -> Operation:
        mutated = operation.deep_clone()
        removable = [p for p in mutated.get_leaves() if p.has_value() and not p.is_required()]
        if not removable:
            return mutated
        chosen = random.choice(removable)
        chosen.remove_value()
        mutated.rebuild_url_from_parts()
        mutated.rebuild_body_from_params()
        return mutated

    def is_error_mutator(self):
        return False

class RefillValueOperationMutator(OperationMutator):
    def find_refillable(self, operation: Operation):
        return [p for p in operation.get_leaves() if p.has_value()]

    def is_operation_mutable(self, operation: Operation) -> bool:
        return len(self.find_refillable(operation)) > 0

    def mutate(self, operation: Operation) -> Operation:
        mutated = operation.deep_clone()
        refillable = [p for p in mutated.get_leaves() if p.has_value()]
        if not refillable:
            return mutated
        p = random.choice(refillable)
        old = p.get_concrete_value()
        attempts = 10
        newv = old
        while attempts > 0 and newv == old:
            if random.choice([True, False]):
                p.set_value_with_provider("same")
            else:
                p.set_value_with_provider("enum_or_example")
            newv = p.get_concrete_value()
            attempts -= 1
        mutated.rebuild_url_from_parts()
        mutated.rebuild_body_from_params()
        return mutated

    def is_error_mutator(self):
        return False

class HttpMethodOperationMutator(OperationMutator):
    METHODS = ["GET","POST","PUT","DELETE","PATCH","OPTIONS","HEAD","TRACE"]

    def is_operation_mutable(self, operation: Operation) -> bool:
        return True

    def mutate(self, operation: Operation) -> Operation:
        mutated = operation.deep_clone()
        methods = set(self.METHODS)
        # don't mutate to DELETE to preserve state (as Java)
        methods.discard("DELETE")
        # random remove uncommon
        if random.choice([True, False]):
            methods.discard("TRACE")
            methods.discard("HEAD")
            methods.discard("OPTIONS")
        # remove current
        methods.discard(operation.method)
        if not methods:
            newm = "GET"
        else:
            newm = random.choice(list(methods))
        mutated.set_method(newm)
        return mutated

    def is_error_mutator(self):
        return True

class MutateRandomParameterWithParameterMutatorOperationMutator(OperationMutator):
    def __init__(self, parameter_mutator: ParameterMutator):
        self.parameter_mutator = parameter_mutator

    def is_operation_mutable(self, operation: Operation) -> bool:
        return any(self.parameter_mutator.is_parameter_mutable(p) for p in operation.get_leaves())

    def mutate(self, operation: Operation) -> Operation:
        mutated = operation.deep_clone()
        candidates = [p for p in mutated.get_leaves() if self.parameter_mutator.is_parameter_mutable(p)]
        if not candidates:
            return mutated
        p = random.choice(candidates)
        old = p.get_concrete_value()
        newp = self.parameter_mutator.mutate(p)
        mutated.rebuild_url_from_parts()
        mutated.rebuild_body_from_params()
        return mutated

    def get_parameter_mutator(self):
        return self.parameter_mutator

    def is_error_mutator(self):
        return self.parameter_mutator.is_error_mutator()

# --------------------------
# IntensificationFuzzer (Python)
# --------------------------

class IntensificationFuzzer:
    def __init__(self, raw_request: str):
        # raw_request is the original full HTTP request string
        # parse into Operation
        op = parse_raw_http_request(raw_request)
        self.base_operation = Operation(op["method"], op["url"], op["headers"], op["body"])

        # register mutators with weights to match the Java example
        self.mutators = []
        self._register_default_mutators()

    def _register_default_mutators(self):
        # AddParameterOperationMutator -> 5
        self.mutators.append((AddParameterOperationMutator(), 5))
        # AddInvalidParameterOperationMutator(new MissingRequiredParameterMutator()) -> 5
        self.mutators.append((AddInvalidParameterOperationMutator(MissingRequiredParameterMutator()), 5))
        # AddInvalidParameterOperationMutator(new WrongTypeParameterMutator()) -> 5
        self.mutators.append((AddInvalidParameterOperationMutator(WrongTypeParameterMutator()), 5))
        # AddInvalidParameterOperationMutator(new ConstraintViolationParameterMutator()) -> 4
        self.mutators.append((AddInvalidParameterOperationMutator(ConstraintViolationParameterMutator()), 4))
        # AddInvalidParameterOperationMutator(new NumberOutOfBoundaryParameterMutator()) -> 4
        self.mutators.append((AddInvalidParameterOperationMutator(NumberOutOfBoundaryParameterMutator()), 4))
        # RemoveParameterOperationMutator() -> 3
        self.mutators.append((RemoveParameterOperationMutator(), 3))
        # RefillValueOperationMutator() -> 10
        self.mutators.append((RefillValueOperationMutator(), 10))
        # HttpMethodOperationMutator() -> 3
        self.mutators.append((HttpMethodOperationMutator(), 3))
        # MutateRandomParameterWithParameterMutatorOperationMutator(new MissingRequiredParameterMutator()) -> 5
        self.mutators.append((MutateRandomParameterWithParameterMutatorOperationMutator(MissingRequiredParameterMutator()), 5))
        # MutateRandomParameterWithParameterMutatorOperationMutator(new WrongTypeParameterMutator()) -> 5
        self.mutators.append((MutateRandomParameterWithParameterMutatorOperationMutator(WrongTypeParameterMutator()), 5))
        # MutateRandomParameterWithParameterMutatorOperationMutator(new ConstraintViolationParameterMutator()) -> 5
        self.mutators.append((MutateRandomParameterWithParameterMutatorOperationMutator(ConstraintViolationParameterMutator()), 5))
        # MutateRandomParameterWithParameterMutatorOperationMutator(new NumberBoundaryParameterMutator()) -> 4
        self.mutators.append((MutateRandomParameterWithParameterMutatorOperationMutator(NumberBoundaryParameterMutator()), 4))
        # MutateRandomParameterWithParameterMutatorOperationMutator(new NumberOutOfBoundaryParameterMutator()) -> 4
        self.mutators.append((MutateRandomParameterWithParameterMutatorOperationMutator(NumberOutOfBoundaryParameterMutator()), 4))

    def generate_test_sequences(self):
        """
        Replicates the Java generateTestSequences logic:
        - For each applicable mutator, run it N times (weight)
        - For each mutated operation, build a raw request and return the list
        """
        test_ops = []
        base = self.base_operation
        for mut, weight in self.mutators:
            if not mut.is_operation_mutable(base):
                continue
            for i in range(weight):
                mutated = mut.mutate(base)
                # ensure url/body updated
                mutated.rebuild_url_from_parts()
                mutated.rebuild_body_from_params()
                raw = build_raw_from_operation(mutated)
                test_ops.append((mut, mutated, raw))
        return test_ops

# --------------------------
# HTTP parsing / building helpers
# --------------------------

def parse_raw_http_request(raw: str):
    lines = raw.splitlines()
    if not lines:
        raise ValueError("Empty raw request")
    request_line = lines[0].strip()
    parts = request_line.split()
    if len(parts) < 3:
        # sometimes user uses relative request like "GET /path HTTP/1.1"
        if len(parts) >= 2:
            method, path_or_url = parts[0], parts[1]
            version = parts[2] if len(parts) >= 3 else "HTTP/1.1"
        else:
            raise ValueError("Invalid request line")
    else:
        method, path_or_url, version = parts[0], parts[1], parts[2]

    # parse headers
    headers = {}
    i = 1
    while i < len(lines):
        line = lines[i].rstrip("\r")
        i += 1
        if line == "":
            break
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip()] = v.strip()

    body = "\n".join(lines[i:]).lstrip("\n")

    # build full url
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        full_url = path_or_url
    else:
        host = headers.get("Host")
        if not host:
            raise ValueError("Missing Host header and request-line has no absolute URL")
        scheme = "https" if host.endswith(":443") or headers.get("X-Forwarded-Proto","").lower()=="https" else "http"
        full_url = f"{scheme}://{host}{path_or_url}"

    return {"method": method, "url": full_url, "headers": headers, "body": body}

def build_raw_from_operation(operation: Operation):
    parsed = urlparse(operation.url)
    path = parsed.path or "/"
    if parsed.query:
        path = path + "?" + parsed.query
    lines = []
    lines.append(f"{operation.method} {path} HTTP/1.1")
    # ensure Content-Length header consistent
    body = operation.body_raw or ""
    headers = dict(operation.headers)
    headers["Content-Length"] = str(len(body.encode() if isinstance(body, str) else len(body)))
    for k, v in headers.items():
        lines.append(f"{k}: {v}")
    lines.append("")
    if body:
        lines.append(body)
    return "\n".join(lines)

# --------------------------
# Async senders (similar to your original style)
# --------------------------

async def send_single(session, raw_request, timeout=20):
    # raw_request is raw HTTP string; parse it into method,url,headers,body
    parsed = parse_raw_http_request(raw_request)
    try:
        async with session.request(parsed["method"], parsed["url"], headers=parsed["headers"], data=parsed["body"], timeout=timeout) as resp:
            status = resp.status
            if 500 <= status < 600:
                # 5xx 时附带响应体（截断），供 Web 系统记录缺陷证据
                try:
                    body = (await resp.text())[:4096]
                except Exception:
                    body = ""
                return {"status": status, "raw": raw_request, "response_body": body}
            return status, raw_request
    except asyncio.TimeoutError:
        return 408, raw_request
    except Exception:
        return 499, raw_request

async def async_batch_send(raw_requests, concurrency=50):
    out = {"2xx": [], "4xx": [], "5xx": []}
    connector = aiohttp.TCPConnector(limit=concurrency)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        tasks = [send_single(session, r) for r in raw_requests]
        results = await asyncio.gather(*tasks)
        for item in results:
            if isinstance(item, dict):
                status, raw = item["status"], item["raw"]
            else:
                status, raw = item
            if 200 <= status < 300:
                out["2xx"].append(raw)
            elif 500 <= status < 600:
                out["5xx"].append(item)
            else:
                out["4xx"].append(raw)
    return out

# --------------------------
# public entrypoint to mimic Java IntensificationFuzzer behavior
# --------------------------

async def fuzz_http_request_async(raw_request: str, concurrency=50):
    fuzzer = IntensificationFuzzer(raw_request)
    test_ops = fuzzer.generate_test_sequences()
    # extract raw requests
    raw_reqs = [raw for (_, _, raw) in test_ops]
    if not raw_reqs:
        # fallback: send the base itself
        raw_reqs = [build_raw_from_operation(fuzzer.base_operation)]
    return await async_batch_send(raw_reqs, concurrency=concurrency)

# --------------------------
# Example usage (same call style you requested)
# --------------------------

if __name__ == "__main__":
    example_raw = """POST http://httpbin.org/post HTTP/1.1
Host: httpbin.org
Content-Type: application/json
Content-Length: 19

{"user":"a","pass":"b"}"""
    example_raw = """GET /live/1/37728/chat/pullMessage?c=37728&v=01000000037728551204203345091865&u=01000000037728551204203345091865&cId=809393471340218380&timestamp=1765512045543&check=ZWFzeWxpYW8xNzY1NTEyMDU1MjIw&force=1&_t=1765512055221&callback=jsonp_1765512055221_788929004909506 HTTP/1.1
Host: group-live2.easyliao.com
Cookie: jesong_global_static_id=6bd000f3-e3c7-4e8e-a449-0bfbd700f1bb
User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:145.0) Gecko/20100101 Firefox/145.0
Accept: */*
Accept-Language: zh-CN,zh;q=0.8,zh-TW;q=0.7,zh-HK;q=0.5,en-US;q=0.3,en;q=0.2
Accept-Encoding: gzip, deflate, br
Referer: https://www.eduei.com/
Sec-Fetch-Dest: script
Sec-Fetch-Mode: no-cors
Sec-Fetch-Site: cross-site
Te: trailers
Connection: keep-alive


"""
    res = asyncio.run(fuzz_http_request_async(example_raw, concurrency=20))
    print("2xx:", len(res["2xx"]))
    print("4xx:", len(res["4xx"]))
    print("5xx:", len(res["5xx"]))
    if res["2xx"]:
        print("--- example 2xx ---")
        print(res["2xx"][0])
