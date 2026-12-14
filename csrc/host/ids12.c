#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
// prefill_token_ids is list[int] of validated vocabulary ids.
static PyObject *pack(PyObject *self, PyObject *args) {
    PyObject *ids;
    if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &ids)) return NULL;
    const Py_ssize_t n = PyList_GET_SIZE(ids);
    PyObject *data = PyByteArray_FromStringAndSize(NULL, n * sizeof(int32_t));
    if (!data) return NULL;
    int32_t *out = (int32_t *)PyByteArray_AS_STRING(data);
    for (Py_ssize_t i=0; i<n; ++i) {
        long id = PyLong_AsLong(PyList_GET_ITEM(ids, i));
        if (id == -1 && PyErr_Occurred()) {Py_DECREF(data); return NULL;}
        out[i] = (int32_t)id;
    }
    return data;
}
static PyMethodDef methods[] = {{"pack", pack, METH_VARARGS, NULL}, {NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT,"ids12",NULL,-1,methods};
PyMODINIT_FUNC PyInit_ids12(void) {return PyModule_Create(&module);}
